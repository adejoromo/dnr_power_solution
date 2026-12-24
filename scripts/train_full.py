"""Full A3 training run: BC warm start + PPO + replay + curriculum + eval.

Records the AblationCost entry for arm A3, seed 0, and the final
greedy-episode quality as the reference point for later arm comparisons.
"""
from pathlib import Path
import sys, time, tracemalloc, torch, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dnr.env.graph_env import GraphDNREnv, RewardWeights
from dnr.io.csv_canonical import validate_and_load
from dnr.models.policy import LoopGateMoE
from dnr.report.profiler import (AblationCost, COUNTERS,
                                  record_ablation_cost,
                                  EffortRecorder, record_solution_effort)
from dnr.schema.contract import KNOWN_OPTIMUM_IEEE33_KW
from dnr.schema.graph import build_graph_data
from dnr.solvers.bfs_balanced import BFSSweepSolver
from dnr.training.train_loop import train_full
from dnr.training.eval_suite import FROZEN_SUITE

DATA_ROOT = Path(__file__).resolve().parents[1] / "data"


def env_factory(network_id, profile_scale, seed):
    tables, meta = validate_and_load(DATA_ROOT / network_id)
    g = build_graph_data(tables, meta)
    e = GraphDNREnv(g, BFSSweepSolver(), max_steps=10, patience=3,
                    profile_scale=profile_scale, seed=seed,
                    weights=RewardWeights(w_loss=1.0, w_vmin=5.0,
                                          w_band=0.5, c_switch=0.01))
    e.reset()
    return e


def main():
    torch.manual_seed(0)
    tables, meta = validate_and_load(DATA_ROOT / "ieee33")
    g = build_graph_data(tables, meta)
    env = GraphDNREnv(g, BFSSweepSolver(), max_steps=10, patience=3,
                      weights=RewardWeights(w_loss=1.0, w_vmin=5.0,
                                            w_band=0.5, c_switch=0.01))
    env.reset()
    pol = LoopGateMoE(K=env.g0.n_ties, d=32)   # gate over open branches
    params = sum(p.numel() for p in pol.parameters())
    print(f"policy params: {params}  baseline: {env.baseline.P_loss_kw:.2f} kW")

    COUNTERS.reset()
    tracemalloc.start()
    t0 = time.perf_counter()

    history = train_full(env, pol, iterations=80, steps_per_iter=20,
                         lr=1e-3, epochs=3, eval_every=20, seed=0,
                         arm="A3", log_every=10, env_factory=env_factory)

    train_wall = time.perf_counter() - t0
    _, py_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    counters = COUNTERS.snapshot()

    # final greedy evaluation at nominal load: training scenarios change
    # env.profile_scale, and the optimum is defined at scale 1.0
    env.profile_scale = 1.0
    env.reset()
    obs = env.observation()
    done = False
    with EffortRecorder("policy_a3_trained", "ieee33", g, arm="A3") as rec:
        while not done:
            cycles = {t: env._cycle_edges(t) for t in env._open_branches()}
            feasible = env.feasible_actions()
            if not feasible: break
            pol.set_solution(env.sol)
            a, _, _ = pol.act(obs, cycles, feasible, greedy=True)
            r = env.step(a)
            obs = r.observation
            done = r.done
        rec.note_quality(env.sol, env.baseline.P_loss_kw,
                         gap_to_best=(env.sol.P_loss_kw - KNOWN_OPTIMUM_IEEE33_KW) / KNOWN_OPTIMUM_IEEE33_KW)
    record_solution_effort(rec.finish())

    ckpt = Path(__file__).resolve().parents[1] / "checkpoints" / "A3_ieee33.pt"
    ckpt.parent.mkdir(exist_ok=True)
    torch.save({"policy": pol.state_dict(), "K": pol.K, "d": pol.d,
                "action_space": "open_branch_exchange"}, ckpt)
    print(f"checkpoint saved: {ckpt}")

    first5 = np.mean([h["mean_rollout_reward"] for h in history[:5]])
    last5  = np.mean([h["mean_rollout_reward"] for h in history[-5:]])
    print(f"\nfinal loss:   {env.sol.P_loss_kw:.2f} kW "
          f"(gap to {KNOWN_OPTIMUM_IEEE33_KW:.2f} kW optimum: "
          f"{100*(env.sol.P_loss_kw-KNOWN_OPTIMUM_IEEE33_KW)/KNOWN_OPTIMUM_IEEE33_KW:.1f}%)")
    print(f"reward first 5 iters: {first5:+.4f}  last 5: {last5:+.4f}")
    print(f"train wall: {train_wall:.1f} s  env steps: {counters['env_steps']}  "
          f"solver calls: {counters['solver_calls']}  "
          f"ppo updates: {counters['ppo_updates']}  "
          f"py peak: {py_peak/1e6:.0f} MB")

    cost = AblationCost(arm="A3", seed=0,
                        env_steps=counters["env_steps"],
                        solver_calls=counters["solver_calls"],
                        ppo_updates=counters["ppo_updates"],
                        parameters=params, train_wall_s=train_wall,
                        peak_mem_mb=py_peak/1e6)
    cost.estimate_energy()
    record_ablation_cost(cost)
    print("cost ledger updated.")


if __name__ == "__main__":
    main()
