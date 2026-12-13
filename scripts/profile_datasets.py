"""Multi-dataset complexity and cost profiler (ALG 23 benchmark mode).

For every canonical dataset in data/ this script:
  1. Profiles validate, build_graph, find_loops, solve (5 repeats each)
  2. Runs the full solve pipeline and records a SolutionEffort entry
  3. Prints a comparison table: N, E, K, solve-time, peak-mem, efficiency

Also accepts DSS files via --dss path/to/master.dss and converts them first.

Usage
-----
  python scripts/profile_datasets.py                     # all data/*/
  python scripts/profile_datasets.py --only ieee33 ieee69
  python scripts/profile_datasets.py --dss data/raw/epri/EPRITestCircuits/ckt5/Master_ckt5.dss
  python scripts/profile_datasets.py --bench             # multi-scale slope fit
"""
from __future__ import annotations

import argparse
import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from dnr.env.graph_env import GraphDNREnv, RewardWeights
from dnr.io.csv_canonical import validate_and_load
from dnr.report.profiler import (
    COUNTERS, EffortRecorder, LOG_PATH, EFFORT_LOG_PATH,
    effort_comparison_table, fit_scaling_slope,
    profile_op, read_log, record_solution_effort,
)
from dnr.schema.graph import build_graph_data
from dnr.schema.loops import find_fundamental_loops
from dnr.solvers.bfs_balanced import BFSSweepSolver

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SOLVER = BFSSweepSolver()


def _canonical_datasets(only: list[str] | None = None) -> list[Path]:
    dirs = []
    for d in sorted(DATA.iterdir()):
        if not d.is_dir() or d.name == "raw":
            continue
        if (d / "bus.csv").exists() and (d / "branch.csv").exists():
            if only is None or d.name in only:
                dirs.append(d)
    return dirs


def profile_one(name: str, data_dir: Path, repeat: int = 5) -> dict | None:
    """Profile all ops on one canonical dataset; return a summary dict."""
    try:
        tables, meta = validate_and_load(data_dir)
        g = build_graph_data(tables, meta)
    except Exception as e:
        print(f"  {name}: SKIP (load failed: {e})")
        return None

    N, E, K = g.n_buses, g.n_edges, g.n_ties
    print(f"\n{'â”€'*55}")
    print(f"  {name}  ({N} buses, {E} branches, {K} ties)")
    print(f"{'â”€'*55}")

    # --- op timings
    r_val   = profile_op("validate",   N, E, lambda: validate_and_load(data_dir),
                          repeats=repeat)
    r_grph  = profile_op("build_graph", N, E, lambda: build_graph_data(tables, meta),
                          repeats=repeat)
    r_loops = profile_op("find_loops", N, E, lambda: find_fundamental_loops(g),
                          repeats=repeat)
    r_solve = profile_op("solve",      N, E, lambda: SOLVER.solve(g),
                          repeats=repeat, extra={"K": K})

    print(f"  validate:    {r_val.measured_ms:8.2f} ms  ({r_val.predicted})")
    print(f"  build_graph: {r_grph.measured_ms:8.2f} ms  ({r_grph.predicted})")
    print(f"  find_loops:  {r_loops.measured_ms:8.2f} ms  ({r_loops.predicted})")
    print(f"  solve:       {r_solve.measured_ms:8.2f} ms  ({r_solve.predicted})")

    # --- full solve pipeline cost
    env = GraphDNREnv(g, SOLVER,
                      weights=RewardWeights(w_loss=2.0, w_vmin=1.0,
                                            w_band=0.5, c_switch=0.05))
    env.reset()
    baseline = env.baseline.P_loss_kw

    COUNTERS.reset()
    tracemalloc.start()
    t0 = time.perf_counter()

    # greedy oracle (1-step lookahead, like tier-1 without policy)
    from dnr.solvers.base import topological_checks
    done = False
    while not done:
        best, best_r = None, -1e18
        since = env.steps_since_improvement
        for a in env.feasible_actions():
            r = env.step(a)
            if not r.info.get("invalid") and r.reward > best_r:
                best_r, best = r.reward, a
            if not r.info.get("invalid"):
                t_, o_ = a
                env.status[t_] = 0; env.status[o_] = 1
                env.g.status = env.status
                assert topological_checks(env.g, env.status)[0]
                env.sol = SOLVER.solve(env.g, env.status)
                env.step_count -= 1
                env.steps_since_improvement = since
        if best is None:
            break
        r2 = env.step(best)
        done = r2.done

    wall = time.perf_counter() - t0
    _, py_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    counters = COUNTERS.snapshot()

    best_v = min(env.visited, key=lambda v: v["P_loss_kw"])
    final_loss = best_v["P_loss_kw"]
    reduction = 100.0 * (baseline - final_loss) / baseline

    print(f"  baseline:    {baseline:.2f} kW  ->  {final_loss:.2f} kW  "
          f"({reduction:.1f}% reduction)")
    print(f"  solver calls: {counters['solver_calls']:4d}   "
          f"wall: {wall:.3f} s   "
          f"peak mem: {py_peak/1e6:.0f} MB")

    # record into ledger
    class _Sol:
        P_loss_kw = final_loss; v_min = env.sol.v_min
        band_fraction = env.sol.band_fraction
    with EffortRecorder("greedy_oracle", name, g) as rec:
        rec.note_quality(_Sol(), baseline_loss_kw=baseline)
    eff = rec.finish()
    record_solution_effort(eff)

    return {
        "network": name, "N": N, "E": E, "K": K,
        "solve_ms": r_solve.measured_ms,
        "wall_s": wall, "solver_calls": counters["solver_calls"],
        "peak_mb": py_peak / 1e6,
        "reduction_pct": reduction,
        "efficiency": eff.efficiency(),
    }


def run_dss(dss_path: str) -> None:
    """Convert and profile a DSS circuit."""
    from dnr.io.dss_io import load_dss
    p = Path(dss_path)
    out_dir = DATA / ("dss_" + p.parent.name)
    print(f"\nConverting DSS: {p}")
    try:
        tables, meta = load_dss(p, out_dir=out_dir)
        g = build_graph_data(tables, meta)
        print(f"  Converted: {g.n_buses} buses, {g.n_edges} branches, "
              f"{g.n_ties} ties -> {out_dir}")
        # validate
        from dnr.io.csv_canonical import validate_and_load
        validate_and_load(out_dir)
        print(f"  Validation: OK")
        # profile
        profile_one("dss_" + p.parent.name, out_dir)
    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback; traceback.print_exc()


def bench_slope() -> None:
    """Fit log-log scaling slopes across all profiled datasets."""
    print("\n=== Scaling slope analysis ===")
    log = read_log(LOG_PATH)
    datasets = sorted({r["n_nodes"] for r in log if r["n_nodes"] > 0})
    print(f"Datasets in log by size: {datasets}")
    for op in ("validate", "build_graph", "find_loops", "solve"):
        slope = fit_scaling_slope(op, log)
        if slope is not None:
            verdict = ("LINEAR" if slope < 1.3
                       else "SUPER-LINEAR" if slope < 1.8
                       else "QUADRATIC")
            print(f"  {op:16s}: slope={slope:.3f}  ({verdict})"
                  f"  â€” predicted {REGISTRY.get(op, ('?',))[0]}")
        else:
            print(f"  {op:16s}: insufficient data (need >= 2 network sizes)")

    from dnr.report.profiler import REGISTRY
    # effort comparison table
    rows = effort_comparison_table()
    if rows:
        print("\n=== Cost per network (greedy oracle) ===")
        print(f"  {'Network':20s} {'N':4s} {'K':3s} {'solve_ms':9s} "
              f"{'wall_s':7s} {'calls':6s} {'mem_MB':7s} "
              f"{'reduction%':11s} {'reduction/s':11s}")
        for r in sorted(rows, key=lambda x: x["N"]):
            eff = r.get("efficiency", {})
            print(f"  {r['network']:20s} {r['N']:4d} {r['K']:3d} "
                  f"{r.get('solve_ms', 0):9.2f} "
                  f"{r['wall_s']:7.3f} {r['solver_calls']:6d} "
                  f"{r['peak_mem_mb']:7.1f} "
                  f"{r['loss_reduction_pct']:11.2f} "
                  f"{eff.get('reduction_per_second', 0):11.2f}")


def main():
    ap = argparse.ArgumentParser(description="Profile datasets for complexity")
    ap.add_argument("--only", nargs="*", help="Dataset names to profile")
    ap.add_argument("--dss",  nargs="*", help="DSS master file paths to convert+profile")
    ap.add_argument("--bench", action="store_true", help="Print scaling slopes")
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    if args.dss:
        for dss_path in args.dss:
            run_dss(dss_path)
        return

    datasets = _canonical_datasets(args.only)
    if not datasets:
        print("No canonical datasets found under data/")
        return

    print(f"Profiling {len(datasets)} datasets (repeats={args.repeats}):")
    results = []
    for d in datasets:
        r = profile_one(d.name, d, repeat=args.repeats)
        if r:
            results.append(r)

    if args.bench or len(results) > 1:
        bench_slope()


if __name__ == "__main__":
    main()


