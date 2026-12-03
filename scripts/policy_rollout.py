"""Untrained-policy episode through GraphDNREnv: the env<->policy bridge.

Measures per-decision latency of the policy path (no solver lookahead -
that is the whole point of learning) and records the SolutionEffort entry.
An untrained policy will not improve the network much; this run proves the
wiring and establishes the speed baseline the trained checkpoint must hit.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import time
import torch

from dnr.env.graph_env import GraphDNREnv
from dnr.io.csv_canonical import validate_and_load
from dnr.models.policy import LoopGateMoE
from dnr.report.profiler import EffortRecorder, record_solution_effort
from dnr.schema.graph import build_graph_data
from dnr.solvers.bfs_balanced import BFSSweepSolver

DATA = Path(__file__).resolve().parents[1] / "data" / "ieee33"

torch.manual_seed(0)


def main():
    tables, meta = validate_and_load(DATA)
    g = build_graph_data(tables, meta)
    env = GraphDNREnv(g, BFSSweepSolver(), max_steps=15, patience=3)
    obs = env.reset()
    pol = LoopGateMoE(K=5, d=32)
    print(f"baseline: {env.baseline.P_loss_kw:.2f} kW")

    with EffortRecorder("policy_untrained", "ieee33", g, arm="A3") as rec:
        done, decisions = False, 0
        while not done:
            pol.set_solution(env.sol)
            cycles = {t: env._cycle_edges(t) for t in env._open_ties()}
            feasible = env.feasible_actions()
            if not feasible:
                break

            def decide():
                a, _, _ = pol.act(obs, cycles, feasible, greedy=False)
                return a

            action = rec.time_decision(decide)
            if action is None:
                break
            r = env.step(action)
            decisions += 1
            obs = r.observation
            done = r.done
            if not r.info.get("invalid"):
                print(f"step {decisions:2d}: loss {r.info['P_loss_kw']:8.2f} kW  "
                      f"reward {r.reward:+.4f}")
        rec.note_quality(env.sol, baseline_loss_kw=env.baseline.P_loss_kw)

    eff = rec.finish()
    record_solution_effort(eff)
    print(f"\nfinal: {env.sol.P_loss_kw:.2f} kW after {decisions} decisions")
    print(f"decision latency: {eff.decision_latency_ms:.2f} ms   "
          f"solver calls: {eff.solver_calls}   wall: {eff.wall_time_s:.2f} s")


if __name__ == "__main__":
    main()
