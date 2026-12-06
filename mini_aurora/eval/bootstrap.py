"""95% bootstrap confidence interval for τ̄ over requests (the PT-01 / PT-03 method).

    python -m mini_aurora.eval.bootstrap <serve_*.jsonl> [...]
    python -m mini_aurora.eval.bootstrap --paired <A serve_*.jsonl> <B serve_*.jsonl>   # CI of τ̄_B − τ̄_A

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


def paired_diff_ci(a: list[dict], b: list[dict], n: int = 2000, seed: int = 0,
                   level: float = 0.95) -> tuple[float, float, float]:
    """(τ̄_b − τ̄_a, lower, upper) for two serves of the same requests, paired by ``request_id``.

    Each resample draws request ids with replacement and recomputes both τ̄ on those same requests, so the
    request-to-request spread that both drafts share cancels and the interval is much tighter than two separate CIs.
    """
    ia, ib = {r["request_id"]: r for r in a}, {r["request_id"]: r for r in b}
    ids = sorted(ia.keys() & ib.keys())
    if not ids:
        return 0.0, 0.0, 0.0
    pa, pb = [ia[i] for i in ids], [ib[i] for i in ids]
    m, rnd = len(ids), random.Random(seed)
    vals = []
    for _ in range(n):
        idx = [rnd.randrange(m) for _ in range(m)]
        vals.append(tau([pb[j] for j in idx]) - tau([pa[j] for j in idx]))
    vals.sort()
    return tau(pb) - tau(pa), _percentile(vals, (1 - level) / 2 * 100), _percentile(vals, (1 + level) / 2 * 100)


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
    p.add_argument("--paired", action="store_true",
                   help="exactly two logs A B of the same requests: CI of τ̄_B − τ̄_A, paired by request id")
    args = p.parse_args()
    if args.paired:
        if len(args.logs) != 2:
            p.error("--paired takes exactly two logs: A B")
        a, b = read_records(args.logs[0]), read_records(args.logs[1])
        d, lo, hi = paired_diff_ci(a, b, args.n, args.seed)
        print(f"B − A: Δτ̄ {d:+.3f}  95% CI {lo:+.3f}–{hi:+.3f}  (paired over {len({r['request_id'] for r in a} & {r['request_id'] for r in b})}"
              f" requests)\n  A {args.logs[0]}: τ̄ {tau(a):.3f}\n  B {args.logs[1]}: τ̄ {tau(b):.3f}")
        return
    for log in args.logs:
        records = read_records(log)
        lo, hi = bootstrap_ci(records, args.n, args.seed)
        print(f"{log}: τ̄ {tau(records):.3f}  95% CI {lo:.3f}–{hi:.3f}  (n={len(records)} requests)")


if __name__ == "__main__":
    main()
