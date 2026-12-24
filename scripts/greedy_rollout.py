"""Tier-1 style verified greedy rollout through GraphDNREnv (no policy yet).

Evaluates every feasible exchange at each step (full 1-step lookahead over
the solver oracle), applies the best, and records the cost of arriving at
the final configuration (SolutionEffort). This is the mechanics of ALG 21
tier 1 minus the policy ranking, and the reference point the trained policy
must beat on speed.
"""
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dnr.env.graph_env import GraphDNREnv
from dnr.io.csv_canonical import validate_and_load
from dnr.report.profiler import EffortRecorder, record_solution_effort
from dnr.schema.contract import KNOWN_OPTIMUM_IEEE33_KW
from dnr.schema.graph import build_graph_data
from dnr.solvers.base import topological_checks
from dnr.solvers.bfs_balanced import BFSSweepSolver

DATA = Path(__file__).resolve().parents[1] / "data" / "ieee33"


def greedy_rollout(env):
    history = []
    done = False
    while not done:
        best, best_r = None, -1e18
        for a in env.feasible_actions():
            r = env.step(a)
            if r.info.get("invalid"):
                continue
            if r.reward > best_r:
                best_r, best = r.reward, a
            # revert the trial exchange
            t_, o_ = a
            env.status[t_] = 0
            env.status[o_] = 1
            env.g.status = env.status
            assert topological_checks(env.g, env.status)[0]
            env.sol = env.solver.solve(env.g, env.status)
            env.step_count -= 1
            env.steps_since_improvement -= 1
        if best is None:
            break
        res = env.step(best)
        history.append((env.step_count, res.info["P_loss_kw"], res.reward))
        done = res.done
    return history, env.sol


def main():
    tables, meta = validate_and_load(DATA)
    g = build_graph_data(tables, meta)
    env = GraphDNREnv(g, BFSSweepSolver(), max_steps=15, patience=3)
    env.reset()
    print(f"baseline: {env.baseline.P_loss_kw:.2f} kW  "
          f"v_min {env.baseline.v_min:.5f}")

    with EffortRecorder("greedy_rollout", "ieee33", g) as rec:
        for _ in range(50):                    # decision timing probes
            rec.time_decision(lambda: None)
        history, sol = greedy_rollout(env)
        for (step, loss, r) in history:
            print(f"step {step:2d}: loss {loss:8.2f} kW  reward {r:+.4f}")
        rec.note_quality(sol, baseline_loss_kw=env.baseline.P_loss_kw,
                         gap_to_best=(sol.P_loss_kw - KNOWN_OPTIMUM_IEEE33_KW) / KNOWN_OPTIMUM_IEEE33_KW
                         if sol.P_loss_kw > KNOWN_OPTIMUM_IEEE33_KW else 0.0)

    eff = rec.finish()
    record_solution_effort(eff)
    print(f"\nfinal: {sol.P_loss_kw:.2f} kW  "
          f"(reduction {eff.loss_reduction_pct:.1f}% vs baseline, "
          f"gap to known optimum {KNOWN_OPTIMUM_IEEE33_KW:.2f} kW: {100*eff.gap_to_best:.1f}%)")
    print(f"solver calls: {eff.solver_calls}  wall: {eff.wall_time_s:.2f} s  "
          f"memory: {eff.peak_mem_mb:.0f} MB")
    print("efficiency:", eff.efficiency())


if __name__ == "__main__":
    main()
