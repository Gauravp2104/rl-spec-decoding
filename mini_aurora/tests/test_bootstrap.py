"""mini_aurora.eval.bootstrap: reproducible, contains the point estimate, tightens with more requests."""

import random

from mini_aurora.eval.bootstrap import bootstrap_ci, paired_diff_ci, tau


def _records(n: int, seed: int) -> list[dict]:
    rnd = random.Random(seed)
    return [{"accepted": [rnd.choice([0, 0, 1, 1, 2, 3]) for _ in range(rnd.randint(40, 90))]} for _ in range(n)]


def test_ci_contains_tau_and_reproduces():
    records = _records(100, 1)
    lo, hi = bootstrap_ci(records, n=500)
    assert lo <= tau(records) <= hi
    assert (lo, hi) == bootstrap_ci(records, n=500)
    assert (lo, hi) != bootstrap_ci(records, n=500, seed=1)


def test_ci_narrows_with_more_requests():
    narrow = bootstrap_ci(_records(400, 2), n=500)
    wide = bootstrap_ci(_records(25, 2), n=500)
    assert narrow[1] - narrow[0] < wide[1] - wide[0]


def test_empty():
    assert bootstrap_ci([]) == (0.0, 0.0)
    assert paired_diff_ci([], []) == (0.0, 0.0, 0.0)


def _with_ids(records: list[dict]) -> list[dict]:
    return [{"request_id": f"r{i}", **r} for i, r in enumerate(records)]


def test_paired_diff_is_tighter_than_separate_cis():
    a = _with_ids(_records(100, 3))
    rnd = random.Random(4)  # b = a plus one extra accepted token on ~3% of rounds: same requests, small real gain
    b = [{"request_id": r["request_id"], "accepted": [x + (rnd.random() < 0.03) for x in r["accepted"]]} for r in a]
    d, lo, hi = paired_diff_ci(a, list(reversed(b)), n=500)  # pairing is by id, not order
    assert abs(d - (tau(b) - tau(a))) < 1e-9 and 0 < lo <= d <= hi
    sep_a, sep_b = bootstrap_ci(a, n=500), bootstrap_ci(b, n=500)
    assert hi - lo < (sep_a[1] - sep_a[0]) / 2 and sep_b[0] < sep_a[1]  # separate CIs overlap, the paired one excludes 0


def test_paired_uses_only_shared_ids():
    a = _with_ids(_records(10, 5))
    d, lo, hi = paired_diff_ci(a, a[:5], n=200)
    assert d == tau(a[:5]) - tau(a[:5]) == 0 and lo == hi == 0
