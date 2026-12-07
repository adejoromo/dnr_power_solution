"""Full ablation study runner (ALG 28).

Runs all five learning arms (A1-A3, B1, B2) plus the reference arm (R0)
under identical budgets and frozen evaluation, each over >= 5 seeds, then
computes bootstrap confidence intervals and prints the comparison table.
Only differences that survive CI overlap inspection are claimed.

Usage:
  python scripts/run_ablation.py --arms A3 R0 --seeds 0 1 --iters 30
  python scripts/run_ablation.py          # full run (slow)
"""
from pathlib import Path
import sys, argparse, json
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dnr.training.ablation import (run_arm, ablation_summary,
                                    compare_arms, ArmResult)

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arms", nargs="+",
                   default=["A1", "A2", "A3", "B1", "B2", "R0"])
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--iters", type=int, default=100,
                   help="PPO iterations per arm/seed (full run uses 500k env steps)")
    p.add_argument("--out", default=str(ROOT / "reports" / "ablation_summary.json"))
    args = p.parse_args()

    seeds = args.seeds
    results: dict[str, list[ArmResult]] = {}

    for arm in args.arms:
        print(f"\n{'='*60}")
        print(f"Running arm {arm} (seeds={seeds or 'from config'}) ...")
        print(f"{'='*60}")
        try:
            res = run_arm(arm, seeds=seeds, iters=args.iters)
            results[arm] = res
            if res:
                mean = sum(r.overall for r in res) / len(res)
                print(f"Arm {arm}: {len(res)} seeds, mean overall = {mean:.4f}")
        except Exception as e:
            print(f"Arm {arm} failed: {e}")

    print("\n" + "="*60)
    print("ABLATION SUMMARY")
    print("="*60)
    summary = ablation_summary(results)

    print("\nPer-arm results (mean overall gap, 95% CI):")
    for arm, s in summary["per_arm"].items():
        print(f"  {arm:4s}: {s['mean_overall']:.4f}  "
              f"CI [{s['ci_95'][0]:.4f}, {s['ci_95'][1]:.4f}]  "
              f"n={s['n_seeds']}  "
              f"wall={s['mean_train_wall_s']:.0f}s  "
              f"mem={s['mean_peak_mem_mb']:.0f}MB")

    print("\nComparisons (claimable = CI non-overlapping):")
    for c in summary["comparisons"]:
        flag = "[CLAIMABLE]" if c.get("claimable") else "[not significant]"
        print(f"  {c['arms']:10s}: diff={c.get('diff_mean', 0):+.4f}  "
              f"{flag}  {c.get('interpretation', '')}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nFull summary written to {args.out}")


if __name__ == "__main__":
    main()
