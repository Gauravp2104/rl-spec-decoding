"""95% bootstrap confidence interval for τ̄ over requests (the PT-01 / PT-03 method).

    python -m mini_aurora.eval.bootstrap <serve_*.jsonl> [...]

Each serve log holds one record per request with its per-round ``accepted`` list. A resample draws the same number
of requests with replacement, τ̄ is recomputed over all their rounds, and the interval is the 2.5th and 97.5th
percentile of 2,000 resamples (``random.Random(seed)``, so the numbers reproduce). CIs are over requests, not over
training seeds.
"""

import argparse
import json
import random
from pathlib import Path



def tau(records: list[dict]) -> float:
    """Mean accepted draft tokens per round over all rounds of ``records`` (same as ``metrics.tau``; kept local so
    the table can run without torch / transformers)."""
    rounds = [a for r in records for a in r["accepted"]]
    return sum(rounds) / len(rounds) if rounds else 0.0


def bootstrap_ci(records: list[dict], n: int = 2000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """(lower, upper) of the ``level`` interval for τ̄ over the requests in ``records``."""
    m = len(records)
    if m == 0:
        return 0.0, 0.0
    rnd = random.Random(seed)
    vals = sorted(tau([records[rnd.randrange(m)] for _ in range(m)]) for _ in range(n))
    return _percentile(vals, (1 - level) / 2 * 100), _percentile(vals, (1 + level) / 2 * 100)


def _percentile(sorted_vals: list[float], q: float) -> float:
    """numpy's default (linear interpolation) percentile of an already sorted list."""
    pos = (len(sorted_vals) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def read_records(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logs", nargs="+", help="serve_*.jsonl files")
    p.add_argument("-n", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    for log in args.logs:
        records = read_records(log)
        lo, hi = bootstrap_ci(records, args.n, args.seed)
        print(f"{log}: τ̄ {tau(records):.3f}  95% CI {lo:.3f}–{hi:.3f}  (n={len(records)} requests)")


if __name__ == "__main__":
    main()
