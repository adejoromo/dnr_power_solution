"""Solve canonical datasets from scratch (no trained checkpoint).

For each canonical folder (data/<name>/ or a converted folder):
  1. validate and load (ALG 1-3)
  2. baseline power flow on the as-given switch configuration (ALG 4)
  3. reconfiguration by branch-exchange simulated annealing (ALG 18),
     labelled "heuristic": it is not an exact optimum
  4. re-verify the returned configuration with the power-flow solver
  5. write one JSON record per dataset to reports/solve_from_scratch.json

Usage:
  python scripts/solve_from_scratch.py data/ieee33 data/ieee69 --sa-budget 1000
  python scripts/solve_from_scratch.py reports/converted/epri_ckt7 --sa-budget 500
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dnr.audit.heuristic_ref import branch_exchange_sa  # noqa: E402
from dnr.io.csv_canonical import validate_and_load  # noqa: E402
from dnr.schema.graph import build_graph_data  # noqa: E402
from dnr.schema.loops import find_fundamental_loops  # noqa: E402
from dnr.solvers.bfs_balanced import BFSSweepSolver  # noqa: E402

OUT = ROOT / "reports" / "solve_from_scratch.json"


def solve_one(folder: Path, sa_budget: int, seed: int) -> dict:
    rec: dict = {"dataset": str(folder), "status": "ok"}
    t0 = time.perf_counter()
    tables, meta = validate_and_load(folder)
    g = build_graph_data(tables, meta)
    solver = BFSSweepSolver()
    rec.update(buses=g.n_buses, branches=g.n_edges, ties=g.n_ties,
               base_kv=meta.base_kv, base_mva=meta.base_mva)

    base = solver.solve(g, g.status)
    if not base.valid or not base.converged:
        rec.update(status="baseline_invalid", reason=base.reason)
        return rec
    rec.update(baseline_loss_kw=round(base.P_loss_kw, 3),
               baseline_vmin=round(base.v_min, 4),
               baseline_band_fraction=round(base.band_fraction, 4))

    loops = find_fundamental_loops(g)
    res = branch_exchange_sa(g, loops, budget=sa_budget, seed=seed)
    best_status = np.asarray(res.status, dtype=int)
    best = solver.solve(g, best_status)           # independent re-verification
    if not best.valid or not best.converged:
        rec.update(status="reference_invalid", reason=best.reason)
        return rec

    changed = int(np.sum(best_status != g.status))
    rec.update(best_loss_kw=round(best.P_loss_kw, 3),
               best_vmin=round(best.v_min, 4),
               best_band_fraction=round(best.band_fraction, 4),
               loss_reduction_pct=round(
                   100.0 * (base.P_loss_kw - best.P_loss_kw) / base.P_loss_kw, 2)
               if base.P_loss_kw > 0 else 0.0,
               switches_changed=changed,
               open_ties_after=[int(e) for e in g.tie_mask
                                if best_status[e] == 0],
               gap_label=res.gap_label,
               sa_budget=sa_budget,
               wall_s=round(time.perf_counter() - t0, 2))
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--sa-budget", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    records = []
    for folder in args.folders:
        folder = folder if folder.is_absolute() else (ROOT / folder)
        print(f"solving {folder} ...", flush=True)
        try:
            rec = solve_one(folder, args.sa_budget, args.seed)
        except Exception as e:                      # keep going for the other sets
            rec = {"dataset": str(folder), "status": "error",
                   "reason": f"{type(e).__name__}: {e}"}
        records.append(rec)
        print("  " + json.dumps({k: v for k, v in rec.items()
                                  if k != "open_ties_after"}), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if args.out.exists():
        try:
            existing = json.loads(args.out.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = []
    by_name = {r["dataset"]: r for r in existing}
    for r in records:
        by_name[r["dataset"]] = r
    args.out.write_text(json.dumps(list(by_name.values()), indent=2),
                        encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
