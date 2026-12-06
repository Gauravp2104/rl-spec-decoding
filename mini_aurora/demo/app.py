"""Live demo, "GRPO for speculative decoding" (Gradio): stream a draft + target generation, color the tokens the
draft guessed, and show τ̄, tokens per target pass, the speedup and the lossless check as it runs.

    MINI_AURORA_TARGET=Qwen/Qwen3-1.7B MINI_AURORA_DRAFT_CONFIG=examples/zaratan-qwen3-1.7b/draft_config.json \\
        python -m mini_aurora.demo.app                      # the GRPO-03 kl_grpo release in outputs/grpo03_kl_grpo_release

With no ``--draft``, the demo serves the GRPO-03 ``kl_grpo`` release (``gh release download grpo03-kl-grpo-v1``).

Both environment variables are needed for the 1.7B drafts (they are read at import, as in pt02_common.sh);
without them the target and draft config default to Qwen3-0.6B.

Each ``--draft NAME=PATH`` replaces that default and adds a draft to the dropdown (a checkpoint file, or a directory with ``latest.txt``);
drafts load on first use. ``day-0`` (an untrained draft) is always listed: correct output, τ̄ ≈ 0, slower than the
target alone, which shows why the draft has to be trained. Generation is greedy, so the speculative output must be
token-identical to target-only decoding; with "compare" on, the page runs both and checks it.

Target and drafts run in fp32 by default (the setting the losslessness tests use); ``--bf16`` is faster but can
flip near-tied argmaxes. One request runs at a time (bs = 1, as in ``server.serve``).
"""

import argparse
import json
import os
import queue
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import torch
from transformers.generation.streamers import BaseStreamer

from mini_aurora.baseline.checkpoint import latest_checkpoint, load_draft
from mini_aurora.demo.render import (
    CSS,
    RoundStats,
    TokenText,
    header_html,
    legend_html,
    plain_html,
    round_tags,
    stats_html,
    tokens_html,
)
from mini_aurora.device import get_device
from mini_aurora.models.draft import build_draft
from mini_aurora.models.target import DEFAULT_TARGET, load_target, load_tokenizer
from mini_aurora.models.vocab import DEFAULT_VOCAB, load_vocab_mapping
from mini_aurora.server.drafter import Drafter
from mini_aurora.server.reference import encode_prompt, reference_generate
from mini_aurora.server.spec_decode import RoundEvent, speculative_generate

DAY0 = "day-0 (untrained)"
# label -> (k, tree_topk, tree_beam). The first is the default: on an M-series Mac it is the only one faster than the
# target alone (the drafter is cache-free, so deep chains / trees cost more draft time than they save). The tree is
# the eval setting (serve_heldout_k6_topk3_beam8): highest τ̄, the number the GRPO results report.
MODES = {
    "Chain · K = 3 (fastest here)": (3, 1, 1),
    "Chain · K = 6": (6, 1, 1),
    "Tree · depth 6, top-3, beam 8 (eval setting, highest τ̄)": (6, 3, 8),
}
# The checkpoint the demo serves by default: the GRPO-03 arm (reward + full KL), and where its release unpacks.
DEFAULT_DRAFTS = {"kl_grpo": "outputs/grpo03_kl_grpo_release"}
# Release tag per checkpoint directory name, for the header.
RELEASES = {
    "grpo03_kl_grpo_release": "grpo03-kl-grpo-v1",
    "grpo03_kl2_release": "grpo03-kl2-v1",
    "grpo02_kl_release": "grpo02-kl-v1",
    "pt02_b1_release": "pt02-b1-v1",
}
# (label, prompt): one per domain the eval reports.
EXAMPLES = [
    ("Chat", "Explain what a hash map is and when you would use one, in a short paragraph."),
    ("Code", "Write a Python function that checks whether a string is a palindrome, with a docstring."),
    ("Math", "A train travels 180 km in 2.5 hours. What is its average speed in km/h? Show your steps."),
    ("SQL", "Write a SQL query that returns the 5 customers with the highest total order value."),
]
_DONE = object()


def stream_thread(run: Callable[[Callable], object]) -> Iterator:
    """Run ``run(emit)`` in a thread; yield every ``emit(x)`` as it happens, then ``("result", value)``."""
    q: queue.Queue = queue.Queue()

    def target() -> None:
        try:
            q.put(("result", run(lambda x: q.put(("item", x)))))
        except BaseException as e:  # noqa: BLE001  (re-raised in the caller's thread)
            q.put(("error", e))
        q.put(_DONE)

    threading.Thread(target=target, daemon=True).start()
    while (msg := q.get()) is not _DONE:
        kind, value = msg
        if kind == "error":
            raise value
        yield msg


class _TokenStreamer(BaseStreamer):
    """HF streamer: skips the prompt (first ``put``), forwards each new token ID."""

    def __init__(self, emit: Callable[[int], None]) -> None:
        self.emit, self.seen_prompt = emit, False

    def put(self, value: torch.Tensor) -> None:
        if not self.seen_prompt:
            self.seen_prompt = True
            return
        for token in value.view(-1).tolist():
            self.emit(token)

    def end(self) -> None:
        pass


class Engine:
    """The target, its tokenizer and the drafts (loaded on first use); one generation at a time."""

    def __init__(self, target_path: str, drafts: dict[str, str], device: torch.device, dtype: torch.dtype,
                 vocab: str = DEFAULT_VOCAB) -> None:
        self.target_path, self.device, self.dtype, self.vocab = target_path, device, dtype, vocab
        print(f"loading target {target_path} ({dtype}, {device})")
        self.target, self.tokenizer = load_target(target_path, device=device, dtype=dtype), load_tokenizer(target_path)
        self.paths = dict(drafts)
        self._drafters: dict[str, Drafter] = {}
        self.files: dict[str, Path] = {}  # name -> checkpoint file actually loaded
        self.lock = threading.Lock()

    @property
    def names(self) -> list[str]:
        return [*self.paths, DAY0]

    def drafter(self, name: str) -> Drafter:
        if name not in self._drafters:
            if name == DAY0:
                draft = build_draft(self.target, load_vocab_mapping(self.vocab), device=self.device, dtype=self.dtype)
                self._drafters[name] = Drafter(draft, k=6, version=0)
            else:
                path = Path(self.paths[name])
                if path.is_dir():
                    path = latest_checkpoint(path) or path
                if not path.is_file():
                    raise FileNotFoundError(f"draft {name}: no checkpoint at {self.paths[name]}")
                draft, ckpt = load_draft(self.target, path, device=self.device, dtype=self.dtype)
                self._drafters[name] = Drafter(draft, k=6, version=ckpt["step"])
                self.files[name] = path
                print(f"loaded draft {name}: {path} (step {ckpt['step']})")
        return self._drafters[name]

    def chips(self, name: str) -> list[tuple[str, str]]:
        """Header facts for a draft: checkpoint, release, target, and its held-out eval numbers if they ship with it."""
        if name == DAY0:
            return [("checkpoint", DAY0), ("target", self.target_path)]
        drafter, path = self.drafter(name), self.files[name]
        chips = [("checkpoint", f"{name} · step {drafter.version}")]
        if release := RELEASES.get(path.parent.name):
            chips.append(("release", release))
        chips.append(("target", self.target_path))
        summary = path.parent / "eval_summary.json"
        if summary.is_file():
            ev = json.loads(summary.read_text())
            parts = [f"{label} {ev[key]['tau']:.2f}" for key, label in
                     (("heldout_k6_topk3_beam8", "chat tree"), ("code", "code"), ("math", "math")) if key in ev]
            if parts:
                chips.append(("eval τ̄", " · ".join(parts)))
        return chips

    def encode(self, prompt: str, thinking: bool = False) -> torch.Tensor:
        return encode_prompt(self.tokenizer, prompt, self.device, thinking)

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def speculative(self, ids: torch.Tensor, name: str, mode: tuple[int, int, int], max_new: int) -> Iterator:
        """Yields ``("item", RoundEvent)`` per round, then ``("result", SpecOutput)``."""
        k, topk, beam = mode
        drafter = self.drafter(name)
        return stream_thread(lambda emit: speculative_generate(
            self.target, drafter, ids, max_new_tokens=max_new, k=k, tree_topk=topk, tree_beam=beam, on_round=emit))

    def reference(self, ids: torch.Tensor, max_new: int) -> Iterator:
        """Yields ``("item", token_id)`` per token, then ``("result", ReferenceOutput)``."""
        return stream_thread(lambda emit: reference_generate(self.target, ids, max_new, streamer=_TokenStreamer(emit)))

    def warmup(self) -> None:
        """One short run of each path, so the first live request does not pay MPS / CUDA kernel setup."""
        t = time.perf_counter()
        ids = self.encode("Hello!")
        name = self.names[0]
        for mode in {v[1:]: v for v in MODES.values()}.values():
            for _ in self.speculative(ids, name, mode, 16):
                pass
        for _ in self.reference(ids, 16):
            pass
        print(f"warm-up done in {time.perf_counter() - t:.1f}s")


def build_ui(engine: Engine, min_interval: float = 0.05):
    import gradio as gr

    def run(prompt: str, name: str, mode_label: str, max_new: int, compare: bool, thinking: bool):
        if not prompt.strip():
            raise gr.Error("Type a prompt first.")
        k, topk, beam = MODES[mode_label]
        with engine.lock:
            ids = engine.encode(prompt, thinking)
            text, stats = TokenText(engine.decode), RoundStats(k)
            spec_ids: list[int] = []
            ref_status = plain_html("")
            last = 0.0
            for kind, value in engine.speculative(ids, name, (k, topk, beam), int(max_new)):
                if kind == "result":
                    stats.seconds = value.seconds
                    break
                ev: RoundEvent = value
                text.feed(ev.tokens, round_tags(ev.accepted, len(ev.tokens)), ev.index)
                stats.add(ev.accepted, len(ev.tokens), sum(ev.drafted), ev.seconds, prefill=ev.prefill)
                spec_ids += ev.tokens
                if time.perf_counter() - last >= min_interval:
                    last = time.perf_counter()
                    yield tokens_html(text, k, cursor=True), stats_html(stats), ref_status
            spec_html = tokens_html(text, k)
            yield spec_html, stats_html(stats), ref_status
            if not compare:
                return

            ref_ids: list[int] = []
            ref_start, last = time.perf_counter(), 0.0
            for kind, value in engine.reference(ids, int(max_new)):
                if kind == "result":
                    ref = value
                    break
                ref_ids.append(value)
                if time.perf_counter() - last >= min_interval:
                    last = time.perf_counter()
                    live_tps = len(ref_ids) / (last - ref_start)
                    yield spec_html, stats_html(stats, reference_tps=live_tps), plain_html(engine.decode(ref_ids), True)
            match = ref.new_ids.tolist() == spec_ids
            yield spec_html, stats_html(stats, reference_tps=ref.tokens_per_s, match=match), \
                plain_html(engine.decode(ref.new_ids.tolist()))

    names = engine.names
    subtitle = "A small draft proposes tokens, the target verifies them in one pass. Same output, fewer target passes."
    header = lambda name: header_html("GRPO for speculative decoding", subtitle, engine.chips(name))
    with gr.Blocks(title="GRPO for speculative decoding", css=CSS, theme=gr.themes.Soft()) as ui:
        head = gr.HTML(header(names[0]))
        with gr.Row(equal_height=False):
            with gr.Column(scale=3):
                prompt = gr.Textbox(show_label=False, lines=2, value=EXAMPLES[0][1], placeholder="Type a prompt")
                gr.Examples([p for _, p in EXAMPLES], inputs=prompt, example_labels=[l for l, _ in EXAMPLES],
                            label="Sample prompts")
                go = gr.Button("Generate", variant="primary")
                legend = gr.HTML(legend_html(MODES[next(iter(MODES))][0]))
                spec_out = gr.HTML(plain_html(""))
                with gr.Accordion("Target-only output", open=False):
                    ref_out = gr.HTML(plain_html(""))
            with gr.Column(scale=2):
                stats_out = gr.HTML(stats_html(RoundStats(MODES[next(iter(MODES))][0])))
                with gr.Accordion("Settings", open=False):
                    draft = gr.Dropdown(names, value=names[0], label="Draft checkpoint")
                    mode = gr.Dropdown(list(MODES), value=next(iter(MODES)), label="Drafting")
                    max_new = gr.Slider(16, 512, value=192, step=16, label="Max new tokens")
                    compare = gr.Checkbox(True, label="Compare with target only (speedup + lossless check)")
                    thinking = gr.Checkbox(False, label="Qwen3 thinking mode")
        draft.change(header, draft, head)
        mode.change(lambda m: legend_html(MODES[m][0]), mode, legend)
        inputs, outputs = [prompt, draft, mode, max_new, compare, thinking], [spec_out, stats_out, ref_out]
        go.click(run, inputs, outputs)
        prompt.submit(run, inputs, outputs)
    return ui


def parse_drafts(specs: list[str]) -> dict[str, str]:
    drafts = {}
    for spec in specs:
        name, sep, path = spec.partition("=")
        if not sep:
            name, path = Path(spec).name or spec, spec
        drafts[name.strip()] = path.strip()
    return drafts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--draft", action="append", default=[], help=f"NAME=PATH (checkpoint file or dir); repeatable (default {DEFAULT_DRAFTS})")
    p.add_argument("--target", default=DEFAULT_TARGET, help="target model (default $MINI_AURORA_TARGET or Qwen3-0.6B)")
    p.add_argument("--vocab", default=DEFAULT_VOCAB, help="vocab mapping for the day-0 draft")
    p.add_argument("--bf16", action="store_true", help="bf16 target and drafts (default fp32)")
    p.add_argument("--device", default=None)
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="also open a public gradio.live link")
    args = p.parse_args()

    drafts = parse_drafts(args.draft) if args.draft else dict(DEFAULT_DRAFTS)
    device = get_device(args.device)
    engine = Engine(args.target, drafts, device, torch.bfloat16 if args.bf16 else torch.float32, args.vocab)
    for name in drafts:  # fail now, not mid-demo
        engine.drafter(name)
    if not args.no_warmup:
        engine.warmup()
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    build_ui(engine).queue(default_concurrency_limit=1).launch(server_name=args.host, server_port=args.port,
                                                                 share=args.share)


if __name__ == "__main__":
    main()
