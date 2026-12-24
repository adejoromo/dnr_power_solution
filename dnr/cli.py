"""CLI entry points: dnr-validate / dnr-solve / dnr-train / dnr-bench.

Thin wrappers over the same service-layer functions the API uses, so there
is exactly one implementation of every behaviour (ALG 26 step 7).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def cmd_validate(args):
    from dnr.io.registry import get_catalog, load_network
    from dnr.schema.validate import ValidationError
    if getattr(args, "selfcheck", False):
        # smoke test: validate the first canonical dataset found under data/
        names = get_catalog().names()
        if not names:
            print("selfcheck: the dataset catalogue is empty", file=sys.stderr)
            sys.exit(1)
        path = get_catalog().entry(names[0]).resolved_path()
    else:
        path = Path(args.path)
        if not path.exists() and args.path in get_catalog().names():
            path = get_catalog().entry(args.path).resolved_path()
    try:
        tables, meta = load_network(path)
        print(f"OK  {path.name}: {len(tables.bus)} buses, "
              f"{len(tables.branch)} branches "
              f"({int((tables.branch['status']==1).sum())} closed, "
              f"{int((tables.branch['is_tie']==1).sum())} ties), "
              f"slack bus {meta.slack_bus}")
    except ValidationError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_solve(args):
    from dnr.service.jobs import run_job, JobSpec
    spec = JobSpec(upload_path=args.path,
                   mode="zero_shot",
                   checkpoint=getattr(args, "checkpoint", ""),
                   budget=getattr(args, "budget", 100),
                   seed=getattr(args, "seed", 0))
    report = run_job(spec)
    d = report.as_dict()
    print(json.dumps({
        "loss_before_kw": d["before"]["P_loss_kw"],
        "loss_after_kw":  d["after"]["P_loss_kw"],
        "loss_reduction_pct": d["loss_reduction_pct"],
        "v_min_after":    d["after"]["v_min"],
        "gap":            d["gap"],
        "gap_label":      d["gap_label"],
        "switch_ops":     d["after"]["switch_ops"],
        "no_op":          d["no_op"],
        "wall_s":         d["wall_s"],
    }, indent=2))


def cmd_train(args):
    """Train from one run config (configs/runs/*.yaml or an arm name)."""
    from dnr.config import RunConfig
    from dnr.training.driver import run_training
    cfg_arg = args.config
    cfg = (RunConfig.from_yaml(cfg_arg) if Path(cfg_arg).suffix in (".yaml", ".yml")
           else RunConfig.from_arm(cfg_arg))
    if args.data:
        cfg.dataset = args.data
    seeds = [args.seed] if args.seed is not None else cfg.seeds
    for sd in seeds:
        res = run_training(cfg, seed=sd, parity=args.parity,
                           iterations=args.iters)
        f = res.final
        print(f"seed {sd}: {f['P_loss_kw']:.2f} kW (baseline {f['baseline_kw']:.2f}, "
              f"reference {f['reference_kw']}), vmin {f['v_min']:.4f}, "
              f"in band: {f['in_band']}  -> {res.run_dir}")


def cmd_datasets(args):
    from dnr.io.registry import get_catalog, FORMATS
    cat = get_catalog()
    print(f"formats: {sorted(FORMATS)}")
    for n in cat.names():
        e = cat.entry(n)
        print(f"{n:20s} {e.role:11s} {e.format:10s} {e.path}")


def cmd_serve(args):
    import uvicorn
    host = getattr(args, "host", "0.0.0.0")
    port = getattr(args, "port", 8000)
    uvicorn.run("dnr.service.app:app", host=host, port=port, reload=False)


def cmd_bench(args):
    from dnr.report.profiler import (profile_op, fit_scaling_slope,
                                      read_log, LOG_PATH)
    from dnr.io.csv_canonical import validate_and_load
    from dnr.schema.graph import build_graph_data
    from dnr.solvers.bfs_balanced import BFSSweepSolver
    from dnr.io.registry import get_catalog
    tables, meta = get_catalog().load("ieee33")
    g = build_graph_data(tables, meta)
    solver = BFSSweepSolver()
    for op, fn in [
        ("validate",    lambda: get_catalog().load("ieee33")),
        ("build_graph", lambda: build_graph_data(tables, meta)),
        ("solve",       lambda: solver.solve(g))]:
        r = profile_op(op, g.n_buses, g.n_edges, fn, repeats=5)
        print(f"{op:16s}: {r.measured_ms:.3f} ms  (predicted {r.predicted})")
    slope = fit_scaling_slope("solve")
    if slope:
        print(f"solve log-log slope: {slope:.3f} (ideal ~1.0 for linear)")


def main():
    p = argparse.ArgumentParser(prog="dnr")
    sub = p.add_subparsers(dest="cmd")

    pv = sub.add_parser("validate", help="Validate a canonical dataset")
    pv.add_argument("path", nargs="?", default="data/ieee33")
    pv.add_argument("--selfcheck", action="store_true")
    pv.set_defaults(func=cmd_validate)

    ps = sub.add_parser("solve", help="Solve a dataset with the policy")
    ps.add_argument("path")
    ps.add_argument("--checkpoint", default="")
    ps.add_argument("--budget", type=int, default=100)
    ps.add_argument("--seed", type=int, default=0)
    ps.set_defaults(func=cmd_solve)

    pt = sub.add_parser("train", help="Train the policy from a run config")
    pt.add_argument("config", nargs="?", default="configs/runs/ieee33_A3.yaml",
                    help="a run YAML file, or an arm name such as A3")
    pt.add_argument("--data", default=None, help="catalogue dataset name")
    pt.add_argument("--seed", type=int, default=None)
    pt.add_argument("--iters", type=int, default=None)
    pt.add_argument("--parity", default="if_available",
                    choices=["require", "if_available", "skip"])
    pt.set_defaults(func=cmd_train)

    pd_ = sub.add_parser("datasets", help="List the dataset catalogue")
    pd_.set_defaults(func=cmd_datasets)

    srv = sub.add_parser("serve", help="Start the FastAPI service")
    srv.add_argument("--host", default="0.0.0.0")
    srv.add_argument("--port", type=int, default=8000)
    srv.set_defaults(func=cmd_serve)

    pb = sub.add_parser("bench", help="Benchmark operations")
    pb.set_defaults(func=cmd_bench)

    args = p.parse_args()
    if not args.cmd:
        p.print_help()
        sys.exit(0)
    args.func(args)


if __name__ == "__main__":
    main()
