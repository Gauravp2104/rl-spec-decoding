# Live demo: GRPO for speculative decoding

A Gradio page that runs the project's speculative decoder (`server/spec_decode.py`) on a laptop with the GRPO-03
`kl_grpo` draft (release `grpo03-kl-grpo-v1`, step 14098) and streams it round by round.

- **Header.** The topic, the checkpoint (name, step, release, target) and its H100 eval τ̄ from `eval_summary.json`.
- **Sample prompts.** One click each for Chat, Code, Math and SQL.
- **Output.** Accepted draft tokens are shaded green (darker = deeper guess). The target-only output is in a
  collapsed panel.
- **Metrics.** τ̄ (accepted tokens per round), tokens per target pass, speedup over target-only, the lossless check,
  and α_i. The definitions match `server.log` / `server.serve.summarize`.
- **Settings** (collapsed). Draft checkpoint, chain K 3 / K 6 / eval tree, max tokens, compare, thinking mode.

## Run (Mac, from the repo root)

```bash
uv pip install --python .venv/bin/python -r mini_aurora/requirements-mac.txt   # adds gradio 5.x
gh release download grpo03-kl-grpo-v1 -D outputs/grpo03_kl_grpo_release \
    -p 'draft_step014098.*' -p latest.txt -p eval_summary.json -p SHA256SUMS
python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-1.7B', allow_patterns=['*.json','*.safetensors','*.txt'])"

MINI_AURORA_TARGET=Qwen/Qwen3-1.7B \
MINI_AURORA_DRAFT_CONFIG=examples/zaratan-qwen3-1.7b/draft_config.json \
WANDB_MODE=offline PYTORCH_ENABLE_MPS_FALLBACK=0 \
.venv/bin/python -m mini_aurora.demo.app        # serves outputs/grpo03_kl_grpo_release
# → http://127.0.0.1:7860
```

- Without `--draft`, the page serves `kl_grpo=outputs/grpo03_kl_grpo_release`. Pass `--draft NAME=PATH` (repeatable)
  to compare others, for example `--draft kl_grpo=outputs/grpo03_kl_grpo_release --draft B1=outputs/pt02_b1_release`.
- `--draft` takes a checkpoint file or a directory with `latest.txt`. All drafts load at
  startup, so a bad path fails before the demo starts. `day-0 (untrained)` is always listed: its output is still
  exact, but τ̄ ≈ 0 and it is slower than the target alone, which shows why the draft has to be trained.
- Both environment variables are required for the 1.7B drafts. Without them, the target and the draft config default to
  Qwen3-0.6B, and loading a 1.7B draft fails with `Draft embedding (151936, 1024) != target (151936, 2048)`.
- fp32 by default (the setting the losslessness tests use). `--bf16` is faster but can flip near-tied argmaxes, so
  the "identical" check may fail.
- `--share` adds a public `gradio.live` link, for example to drive the page from another machine. It exposes the page
  to anyone who has the link.
- Startup runs a short warm-up so the first live request doesn't pay for MPS kernel setup. Disable it with
  `--no-warmup`.

## What to expect on an M5 Pro (fp32, Qwen3-1.7B, B1, 84–128 new tokens)

| Drafting | Prompt | τ̄ | tokens / target pass | α1 / α2 / α3 | tok/s (spec vs target) | speedup | identical |
|---|---|---|---|---|---|---|---|
| Chain K = 3 | hash-map (chat) | 1.10 | 2.05 | .60 / .35 / .15 | 35.1 vs 29.1 | **×1.21** | ✓ |
| Chain K = 6 | hash-map (chat) | 1.18 | 2.05 | .62 / .33 / .12 | 23.8 vs 28.4 | ×0.84 | ✓ |
| Tree 6 / 3 / 8 (eval) | hash-map (chat) | **1.97** | **2.80** | .79 / .62 / .31 | 15.0 vs 28.9 | ×0.52 | ✓ |
| Tree 6 / 3 / 8 (eval) | palindrome (code) | 2.02 | 2.91 | .74 / .53 / .35 | 14.3 vs 28.9 | ×0.49 | ✓ |

These are single requests, so treat them as illustrations, not results. The pattern is the point:

- **The tree accepts the most** (τ̄ ≈ 2, close to 3 tokens per target pass), but on the Mac it is the slowest in
  wall-clock time. The drafter is cache-free (it re-reads the whole context at every depth), and a 6-deep, 8-wide tree
  costs more draft time than the target passes it saves. Chain K = 3 is the only setting here that beats the target.
- So on a laptop, **lead with τ̄ and tokens per target pass**, which don't depend on hardware and are the metrics the
  GRPO results report. Use chain K = 3 for the visible speedup, and quote the H100 numbers from the eval for
  wall-clock time.

## Suggested demo flow

1. `day-0`, chain K = 3: correct output, no green, slower than the target. A draft has to be trained.
2. `B1`, chain K = 3: about half the tokens turn green, ×1.2 faster, output still identical.
3. Switch to the tree: τ̄ roughly doubles. Explain why the wall-clock time doesn't follow on this hardware.
4. `B1` → `kl` → `kl_grpo` on the same prompt and tree: τ̄ and α_i go up. This is the project's result, live.

## Files

- `app.py`: model loading (`Engine`), threaded streaming (`stream_thread`), the Gradio page, and the CLI.
- `render.py`: incremental decoding with a source tag per piece (`TokenText`), statistics (`RoundStats`), and HTML.
  It has no gradio or torch dependency.
- Tests: `tests/test_demo.py` (no model) and `tests/test_server.py::test_on_round_events_rebuild_the_output`,
  `::test_reference_streamer` (Qwen3-0.6B).
