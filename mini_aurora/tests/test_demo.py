"""Demo helpers that need no model: incremental decode with tags, round statistics, HTML, threaded streaming."""

import pytest

from mini_aurora.demo.app import parse_drafts, stream_thread
from mini_aurora.demo.render import RoundStats, TokenText, round_tags, stats_html, tokens_html


def decode(ids):
    """Toy byte-level tokenizer: token = one byte; incomplete UTF-8 decodes to U+FFFD like HF's decode."""
    return bytes(ids).decode("utf-8", errors="replace")


def test_round_tags():
    assert round_tags(2, 3) == [1, 2, 0]
    assert round_tags(0, 1) == [0]
    assert round_tags(3, 3) == [1, 2, 3]  # cut at EOS: no target token this round


def test_token_text_holds_split_characters():
    text = TokenText(decode)
    text.feed(list(b"hi "), [0, 1, 2], -1)
    e = "é".encode()  # two bytes: the first alone decodes to U+FFFD
    text.feed([e[0], e[1], ord("!")], [1, 0, 0], 0)
    assert text.text == "hi é!"
    assert [p[0] for p in text.pieces] == ["h", "i", " ", "é", "!"]
    assert text.pieces[3] == ("é", 0, 0)  # the last token's tag
    assert text.pieces[1] == ("i", 1, -1)


def test_round_stats_match_server_definitions():
    from mini_aurora.server.log import acceptance_by_position

    stats = RoundStats(k=3)
    stats.add(0, 1, 0, 0.1, prefill=True)
    for a, n in [(3, 4), (0, 1), (1, 2), (2, 3)]:
        stats.add(a, n, a, 0.5)
    assert stats.rounds == 4 and stats.tokens == 11 and stats.drafted_tokens == 6
    assert stats.tau == pytest.approx(1.5)
    assert stats.alpha == pytest.approx(acceptance_by_position([{"accepted": [3, 0, 1, 2], "k": 3}]))
    assert stats.histogram == [1, 1, 1, 1]
    assert stats.tokens_per_pass == pytest.approx(11 / 5)
    assert stats.tokens_per_s == pytest.approx(22.0)
    html = stats_html(stats, reference_tps=11.0, match=True)
    assert "×2.00" in html and "identical" in html


def test_tokens_html_escapes_and_colors():
    text = TokenText(decode)
    text.feed(list(b"<a>"), [0, 1, 2], 0)
    html = tokens_html(text, k=3)
    assert "&lt;" in html and "<a>" not in html
    assert html.count('class="d"') == 2


def test_stream_thread_yields_then_result_and_raises():
    def run(emit):
        for i in range(3):
            emit(i)
        return "done"

    assert list(stream_thread(run)) == [("item", 0), ("item", 1), ("item", 2), ("result", "done")]

    def boom(emit):
        emit(1)
        raise ValueError("x")

    with pytest.raises(ValueError):
        list(stream_thread(boom))


def test_parse_drafts():
    assert parse_drafts(["B1=outputs/b1", "outputs/grpo/kl"]) == {"B1": "outputs/b1", "kl": "outputs/grpo/kl"}
