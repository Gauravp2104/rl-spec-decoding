"""mini_aurora.eval.bootstrap: reproducible, contains the point estimate, tightens with more requests."""

import random

from mini_aurora.eval.bootstrap import bootstrap_ci, tau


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
