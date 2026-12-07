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
    from dnr.io.csv_canonical import validate_and_load
    from dnr.schema.validate import ValidationError
    if getattr(args, "selfcheck", False):
        # smoke test: validate the first canonical dataset found under data/
        data = Path(__file__).resolve().parents[1] / "data"
        targets = list(data.glob("*/bus.csv"))
        if not targets:
            print("selfcheck: no canonical datasets found under data/", file=sys.stderr)
            sys.exit(1)
        path = targets[0].parent
    else:
        path = Path(args.path)
    try:
        tables, meta = validate_and_load(path)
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
    from dnr.io.csv_canonical import validate_and_load
    from dnr.schema.graph import build_graph_data
    from dnr.env.graph_env import GraphDNREnv, RewardWeights
    from dnr.models.policy import LoopGateMoE
    from dnr.solvers.bfs_balanced import BFSSweepSolver
    from dnr.training.train_loop import train_full
    import torch
    data = getattr(args, "data", "data/ieee33")
    arm  = getattr(args, "arm", "A3")
    iters = getattr(args, "iters", 100)
    tables, meta = validate_and_load(data)
    g = build_graph_data(tables, meta)
    env = GraphDNREnv(g, BFSSweepSolver(),
                      weights=RewardWeights(w_loss=1.0, w_vmin=5.0,
                                            w_band=0.5, c_switch=0.01),
                      max_steps=15, patience=3)
    env.reset()
    pol = LoopGateMoE(K=5, d=32)
    print(f"Training arm {arm} for {iters} iterations on {data}...")
    history = train_full(env, pol, iterations=iters, log_every=10, arm=arm)
    out = Path("checkpoints") / f"{arm}_seed0.pt"
    out.parent.mkdir(exist_ok=True)
    torch.save({"policy": pol.state_dict(), "K": pol.K, "d": pol.d}, out)
    print(f"Checkpoint saved: {out}")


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
    data = Path("data") / "ieee33"
    tables, meta = validate_and_load(data)
    g = build_graph_data(tables, meta)
    solver = BFSSweepSolver()
    for op, fn in [
        ("validate",    lambda: validate_and_load(data)),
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

    pt = sub.add_parser("train", help="Train the policy")
    pt.add_argument("--data", default="data/ieee33")
    pt.add_argument("--arm",  default="A3")
    pt.add_argument("--iters", type=int, default=100)
    pt.set_defaults(func=cmd_train)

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
