"""Train the A3 policy on the 33-bus env, then evaluate greedy episodes.

Demonstrates the ALG 11-12 loop learning: mean rollout reward and greedy
episode loss across training, with an AblationCost record (training wall
time, env steps, solver calls, PPO updates, memory, energy) appended to the
cost ledger - the compute side of the future A3-vs-baselines comparison.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from dnr.env.graph_env import GraphDNREnv, RewardWeights
from dnr.io.csv_canonical import validate_and_load
from dnr.models.policy import LoopGateMoE
from dnr.report.profiler import (AblationCost, COUNTERS, EffortRecorder,
                                 record_ablation_cost,
                                 record_solution_effort)
from dnr.schema.graph import build_graph_data
from dnr.solvers.bfs_balanced import BFSSweepSolver
from dnr.training.sampler import collect_rollout
from dnr.training.ppo import ppo_update

DATA = Path(__file__).resolve().parents[1] / "data" / "ieee33"
ITERS, STEPS = 150, 30


def greedy_episode(env, pol):
    """Greedy policy episode: returns final loss and decisions."""
    obs = env.reset()
    done, decisions = False, 0
    while not done:
        cycles = {t: env._cycle_edges(t) for t in env._open_ties()}
        feasible = env.feasible_actions()
        if not feasible:
            break
        pol.set_solution(env.sol)
        a, _, _ = pol.act(obs, cycles, feasible, greedy=True)
        r = env.step(a)
        decisions += 1
        obs = r.observation if not r.done else obs
        done = r.done
    return env.sol.P_loss_kw, decisions


def main():
    torch.manual_seed(0)
    tables, meta = validate_and_load(DATA)
    g = build_graph_data(tables, meta)
    env = GraphDNREnv(g, BFSSweepSolver(), max_steps=15, patience=3,
                      weights=RewardWeights(w_loss=1.0, w_vmin=5.0,
                                            w_band=0.5, c_switch=0.01))
    env.reset()
    pol = LoopGateMoE(K=5, d=24)

    loss0, _ = greedy_episode(env, pol)
    env.reset()
    print(f"untrained greedy episode: {loss0:.2f} kW "
          f"(baseline {env.baseline.P_loss_kw:.2f})")

    params = sum(p.numel() for p in pol.parameters())
    t_wall0 = __import__("time").perf_counter()
    COUNTERS.reset()
    import tracemalloc
    tracemalloc.start()
    rewards_hist = []
    for it in range(1, ITERS + 1):
        store = collect_rollout(env, pol, STEPS)
        rec = ppo_update(store, pol, epochs=3, lr=1e-3,
                         run_tag=f"train_demo_it{it}")
        rs = [t.reward for t in store]
        rewards_hist.append(np.mean(rs))
        if it % 10 == 0:
            print(f"iter {it:3d}: mean reward {np.mean(rs):+.4f}  "
                  f"pi_loss {rec['pi_loss']:+.4f}  entropy {rec['entropy']:.3f}")
    _, py_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    train_wall = __import__("time").perf_counter() - t_wall0
    counters = COUNTERS.snapshot()

    env.reset()
    loss1, dec = greedy_episode(env, pol)
    print(f"\ntrained greedy episode:  {loss1:.2f} kW after {dec} decisions")
    print(f"reward first-5 iters: {np.mean(rewards_hist[:5]):+.4f}  "
          f"last-5: {np.mean(rewards_hist[-5:]):+.4f}")
    print(f"params: {params}  train wall: {train_wall:.1f} s  "
          f"env steps: {counters['env_steps']}  "
          f"solver calls: {counters['solver_calls']}  "
          f"ppo updates: {counters['ppo_updates']}  "
          f"py alloc peak: {py_peak/1e6:.0f} MB")

    # ---- cost records
    cost = AblationCost(
        arm="A3", seed=0, env_steps=counters["env_steps"],
        solver_calls=counters["solver_calls"],
        ppo_updates=counters["ppo_updates"], parameters=params,
        train_wall_s=train_wall, peak_mem_mb=py_peak / 1e6)
    cost.estimate_energy()
    record_ablation_cost(cost)

    with EffortRecorder("policy_trained", "ieee33", g, arm="A3") as rec:
        obs = env.reset()
        pol.set_solution(env.sol)
        cycles = {t: env._cycle_edges(t) for t in env._open_ties()}
        feasible = env.feasible_actions()

        def decide():
            a, _, _ = pol.act(obs, cycles, feasible, greedy=True)
            return a

        for _ in range(5):
            rec.time_decision(decide)
        rec.note_quality(env.sol, baseline_loss_kw=env.baseline.P_loss_kw)
    record_solution_effort(rec.finish())
    print("cost ledger + effort records appended")


if __name__ == "__main__":
    main()
