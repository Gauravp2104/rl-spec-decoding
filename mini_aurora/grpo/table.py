"""Results table for the GRPO arms: held-out τ̄ on B1's harness plus the live (online) numbers of each run.

    python -m mini_aurora.grpo.table <grpo root>            # e.g. ~/scratch.msai635/rl-spec-decoding/grpo
    python -m mini_aurora.grpo.table <grpo root> --md out.md

Reads ``<root>/eval/<name>/summary.json`` (``grpo_eval.sbatch``) and ``<root>/<name>/summary.json`` (the loop). The
held-out columns are the B1 comparison (release: τ̄ 1.702 at K 6 / top-k 3 / beam 8, 0.970 chain K 3), with a 95%
bootstrap CI over the 100 requests for the tree τ̄ (``mini_aurora.eval.bootstrap``, from the eval's serve log); the live
columns are τ̄ on the training stream as served (sampled paths + baseline tree), first / last 50 requests, and the
mean accepted length of the sampled paths (what the policy itself achieves).
"""

import argparse
import json
from pathlib import Path

from mini_aurora.eval.bootstrap import bootstrap_ci, read_records

LIVE = ["tau", "tau_first_50", "tau_last_50", "path_accepted", "train_steps", "dropped_stale", "staleness_mean"]


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def rows(root: Path) -> list[dict]:
    names = sorted({p.parent.name for p in (root / "eval").glob("*/summary.json")}
                   | {p.parent.name for p in root.glob("*/summary.json") if p.parent.name != "eval"})
    out = []
    for name in names:
        ev, live = load(root / "eval" / name / "summary.json"), load(root / name / "summary.json")
        tree = next((v for k, v in ev.items() if k.startswith("heldout_k")), {})
        log = next(iter((root / "eval" / name).glob("serve_heldout_k*.jsonl")), None)
        ci = bootstrap_ci(read_records(log)) if log else None
        row = {"name": name, "tree_tau": tree.get("tau"), "tree_ci": f"{ci[0]:.3f}–{ci[1]:.3f}" if ci else None,
               "tree_matches": tree.get("matches"),
               "chain_tau": ev.get("heldout", {}).get("tau"), "code_tau": ev.get("code", {}).get("tau"),
               "math_tau": ev.get("math", {}).get("tau"), "tree_tok_s": tree.get("tokens_per_s")}
        row.update({k: live.get(k) for k in LIVE})
        out.append(row)
    return out


def markdown(table: list[dict]) -> str:
    cols = ["name", "tree_tau", "tree_ci", "tree_matches", "chain_tau", "code_tau", "math_tau", "tree_tok_s", *LIVE]
    fmt = lambda v: "–" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))  # noqa: E731
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r[c]) for c in cols) + " |" for r in table]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root")
    p.add_argument("--md", default=None, help="also write the table to this file")
    args = p.parse_args()
    text = markdown(rows(Path(args.root)))
    print(text)
    if args.md:
        Path(args.md).write_text(text + "\n")


if __name__ == "__main__":
    main()
