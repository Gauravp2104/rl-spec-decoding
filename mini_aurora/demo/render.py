"""Pure helpers for the live demo: turn ``RoundEvent``s into colored text and statistics (no gradio, no torch).

- ``TokenText`` decodes a growing token list piece by piece, holding back tokens that end inside a multi-byte
  character, and remembers for every piece whether a draft guess or the target produced it.
- ``RoundStats`` accumulates τ̄, α_i, the accepted-length histogram and tokens per target pass, with the same
  definitions as ``server.log`` / ``server.serve.summarize`` (so the numbers match the eval logs).
- ``*_html`` render those for the page; colors use alpha so they read in light and dark themes.
"""

from dataclasses import dataclass, field
from html import escape

REPLACEMENT = "�"


class TokenText:
    """Incremental decode with a source tag per piece (``0`` = target token, ``i >= 1`` = accepted guess i).

    A piece made of several tokens (a character split across tokens) takes the tag of its last token.
    """

    def __init__(self, decode) -> None:
        self.decode = decode  # list[int] -> str (special tokens skipped)
        self.ids: list[int] = []
        self.pieces: list[tuple[str, int, int]] = []  # (text, tag, round)
        self._emitted = 0

    def feed(self, tokens: list[int], tags: list[int], round_index: int) -> None:
        for token, tag in zip(tokens, tags, strict=True):
            self.ids.append(token)
            text = self.decode(self.ids)
            if text.endswith(REPLACEMENT):
                continue  # mid-character: wait for the next token
            if len(text) > self._emitted:
                self.pieces.append((text[self._emitted :], tag, round_index))
            self._emitted = len(text)

    @property
    def text(self) -> str:
        return "".join(p[0] for p in self.pieces)


def round_tags(accepted: int, n: int) -> list[int]:
    """Tags for a round's ``n`` committed tokens: guesses 1..a, then the target's own token (0)."""
    return [i + 1 if i < accepted else 0 for i in range(n)]


@dataclass
class RoundStats:
    k: int
    accepted: list[int] = field(default_factory=list)
    tokens: int = 0
    drafted_tokens: int = 0
    seconds: float = 0.0

    def add(self, accepted: int, n_tokens: int, n_drafted: int, seconds: float, prefill: bool = False) -> None:
        if not prefill:
            self.accepted.append(accepted)
        self.tokens += n_tokens
        self.drafted_tokens += n_drafted
        self.seconds = seconds

    @property
    def rounds(self) -> int:
        return len(self.accepted)

    @property
    def tau(self) -> float:
        """τ̄: mean accepted guesses per round."""
        return sum(self.accepted) / len(self.accepted) if self.accepted else 0.0

    @property
    def alpha(self) -> list[float]:
        """α_i: fraction of rounds whose guess i was accepted (``server.log.acceptance_by_position``)."""
        n = len(self.accepted)
        return [sum(a >= i for a in self.accepted) / n if n else 0.0 for i in range(1, self.k + 1)]

    @property
    def histogram(self) -> list[int]:
        counts = [0] * (self.k + 1)
        for a in self.accepted:
            counts[min(a, self.k)] += 1
        return counts

    @property
    def tokens_per_pass(self) -> float:
        """New tokens per target forward pass (the prefill is one pass, each round one more)."""
        return self.tokens / (self.rounds + 1) if self.tokens else 0.0

    @property
    def tokens_per_s(self) -> float:
        return self.tokens / self.seconds if self.seconds > 0 else 0.0


# --------------------------------------------------------------------------------------------------- HTML

CSS = """
.gradio-container { max-width: 1180px !important; margin: 0 auto; }
.sd-title { text-align: center; margin: 18px 0 4px; }
.sd-title h1 { font-size: 30px; font-weight: 700; margin: 0; letter-spacing: -.01em; }
.sd-title p { margin: 4px 0 0; opacity: .6; font-size: 14px; }
.sd-ckpt { display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; margin: 10px 0 6px; }
.sd-chip { border: 1px solid rgba(128,128,128,.3); border-radius: 999px; padding: 3px 12px; font-size: 13px; }
.sd-chip b { font-weight: 600; }
.sd-chip.main { border-color: rgba(34,160,90,.7); background: rgba(34,160,90,.12); }
.sd-out { white-space: pre-wrap; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 14px;
          line-height: 1.6; min-height: 14em; max-height: 30em; overflow-y: auto; padding: 12px 14px;
          border: 1px solid rgba(128,128,128,.3); border-radius: 10px; }
.sd-out:empty::before { content: "Output appears here"; opacity: .4; }
.sd-out .d { border-radius: 3px; }
.sd-legend { display: flex; gap: 10px; align-items: center; font-size: 12px; opacity: .75; margin: 2px 0 6px; }
.sd-legend span { padding: 1px 6px; border-radius: 3px; }
.sd-tiles { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; }
.sd-tile { border: 1px solid rgba(128,128,128,.3); border-radius: 10px; padding: 12px 14px; }
.sd-tile .v { font-size: 28px; font-weight: 700; font-variant-numeric: tabular-nums; line-height: 1.1; }
.sd-tile .l { font-size: 12px; opacity: .65; margin-top: 2px; }
.sd-sub { font-size: 12px; opacity: .7; margin: 10px 0 2px; font-variant-numeric: tabular-nums; }
.sd-bars { display: grid; grid-template-columns: 2.2em 1fr 2.8em; gap: 4px 8px; align-items: center;
           font-size: 12px; font-variant-numeric: tabular-nums; margin-top: 4px; }
.sd-bar { height: 10px; border-radius: 3px; background: rgba(34,160,90,.75); }
.sd-h { font-size: 12px; font-weight: 600; opacity: .8; margin: 14px 0 2px; }
.sd-ok { color: rgb(30,150,80); }
.sd-bad { color: rgb(210,60,60); }
"""


def _draft_color(tag: int, k: int) -> str:
    """Green, darker for deeper guesses (guess 1 light, guess K strongest)."""
    alpha = 0.22 + 0.5 * (tag - 1) / max(k - 1, 1)
    return f"background: rgba(34,160,90,{alpha:.2f})"


def tokens_html(text: TokenText, k: int, cursor: bool = False) -> str:
    parts = []
    for piece, tag, rnd in text.pieces:
        body = escape(piece)
        if tag:
            parts.append(f'<span class="d" style="{_draft_color(tag, k)}" title="round {rnd + 1}, guess {tag}">{body}</span>')
        else:
            title = "prefill" if rnd < 0 else f"round {rnd + 1}, target token"
            parts.append(f'<span class="t" title="{title}">{body}</span>')
    if cursor:
        parts.append("▌")
    return f'<div class="sd-out">{"".join(parts)}</div>'


def plain_html(text: str, cursor: bool = False) -> str:
    return f'<div class="sd-out">{escape(text)}{"▌" if cursor else ""}</div>'


def legend_html(k: int) -> str:
    return (f'<div class="sd-legend"><span style="{_draft_color(1, k)}">accepted draft token</span>'
            f'<span style="{_draft_color(k, k)}">deeper guess</span><span>target token</span></div>')


def header_html(title: str, subtitle: str, chips: list[tuple[str, str]]) -> str:
    """Page title plus one chip per (label, value); the first chip is highlighted (the checkpoint)."""
    cells = "".join(f'<span class="sd-chip{" main" if i == 0 else ""}">{escape(label)} <b>{escape(value)}</b></span>'
                    for i, (label, value) in enumerate(chips))
    return (f'<div class="sd-title"><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>'
            f'<div class="sd-ckpt">{cells}</div>')


def _tile(value: str, label: str) -> str:
    return f'<div class="sd-tile"><div class="v">{value}</div><div class="l">{label}</div></div>'


def _bars(rows: list[tuple[str, float, str]]) -> str:
    cells = []
    for label, frac, value in rows:
        cells.append(f"<div>{label}</div><div><div class='sd-bar' style='width:{100 * max(frac, 0.0):.1f}%'></div></div>"
                     f"<div>{value}</div>")
    return f'<div class="sd-bars">{"".join(cells)}</div>'


def stats_html(stats: RoundStats, reference_tps: float | None = None, match: bool | None = None) -> str:
    """Four headline numbers (τ̄, tokens per target pass, speedup, lossless), one line of detail, α_i bars."""
    speedup = f"×{stats.tokens_per_s / reference_tps:.2f}" if reference_tps else "–"
    lossless = "–" if match is None else ('<span class="sd-ok">✓ identical</span>' if match
                                          else '<span class="sd-bad">✗ differs</span>')
    tiles = [
        _tile(f"{stats.tau:.2f}", "τ̄ · accepted tokens / round"),
        _tile(f"{stats.tokens_per_pass:.2f}", "tokens / target pass"),
        _tile(speedup, "speedup vs target only"),
        _tile(lossless, "lossless vs target only"),
    ]
    detail = [f"{stats.tokens_per_s:.1f} tok/s speculative"]
    if reference_tps:
        detail.append(f"{reference_tps:.1f} tok/s target")
    if stats.tokens:
        detail.append(f"{100 * stats.drafted_tokens / stats.tokens:.0f}% of tokens from the draft")
    alpha = _bars([(f"α{i}", a, f"{a:.2f}") for i, a in enumerate(stats.alpha, 1)])
    return (f'<div class="sd-tiles">{"".join(tiles)}</div><div class="sd-sub">{" · ".join(detail)}</div>'
            f'<div class="sd-h">Acceptance by draft position</div>{alpha}')
