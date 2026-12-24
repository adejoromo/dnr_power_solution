"""ALG 28: ablation arm runner.

Runs one arm (A1-A3, B1-B2, R0) under identical budgets with >= 5 seeds,
evaluates on the frozen suite, computes bootstrap confidence intervals, and
records a comparable AblationCost entry. Only differences that survive the
CI overlap inspection are claimed (Concept C18).

Comparisons:
  A3 vs A2 -> isolates the MoE contribution (the publishable claim)
  A2 vs A1 -> isolates the GNN encoder contribution
  B1/B2    -> value-based RL competition (DQN baselines)
  R0       -> reference yardstick for all gap calculations
"""
from __future__ import annotations

import json
import time
import tracemalloc
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
ARMS_DIR = ROOT / "configs" / "arms"
ABLATION_RESULTS_PATH = ROOT / "reports" / "ablation_results.jsonl"


@dataclass
class ArmResult:
    arm: str
    seed: int
    # per eval-axis mean gap-to-reference
    in_distribution: float = 0.0
    out_of_distribution: float = 0.0
    transfer: float = 0.0
    reference: float = 0.0
    overall: float = 0.0
    # training cost
    env_steps: int = 0
    solver_calls: int = 0
    train_wall_s: float = 0.0
    peak_mem_mb: float = 0.0
    parameters: int = 0
    # method metadata
    encoder: str = ""
    policy_head: str = ""
    algorithm: str = ""
    timestamp: float = field(default_factory=time.time)


@dataclass
class BootstrapCI:
    mean: float
    ci_low: float
    ci_high: float
    n_seeds: int

    def overlaps(self, other: "BootstrapCI") -> bool:
        return not (self.ci_high < other.ci_low or other.ci_high < self.ci_low)


def _bootstrap_ci(values: list[float], n_boot: int = 2000,
                  alpha: float = 0.05) -> BootstrapCI:
    rng = np.random.default_rng(0)
    arr = np.array(values, dtype=float)
    means = [rng.choice(arr, len(arr), replace=True).mean()
             for _ in range(n_boot)]
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return BootstrapCI(mean=float(arr.mean()), ci_low=lo, ci_high=hi,
                       n_seeds=len(arr))


def _load_arm_cfg(arm: str) -> dict:
    p = ARMS_DIR / f"{arm}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"arm config not found: {p}")
    return yaml.safe_load(p.read_text(encoding="utf-8"))


ARM_HEADS = ("loop_gate_moe", "dense")
ARM_ENCODERS = ("gnn", "flat")


def _build_policy(cfg: dict, K: int):
    """Build the policy an arm's YAML describes (ALG 28).

    encoder     : gnn | flat           (flat = no message passing)
    policy_head : loop_gate_moe | dense (dense = no gate, no loop features)
    R0 (encoder: none) has no policy.
    """
    from dnr.models.policy import LoopGateMoE
    enc = cfg.get("encoder", "gnn")
    head = cfg.get("policy_head", "dense")
    d = int(cfg.get("d_model", 32))
    layers = int(cfg.get("n_layers", 2))
    if enc == "none":
        return None
    if enc not in ARM_ENCODERS:
        raise ValueError(f"arm encoder {enc!r} is not implemented; use {ARM_ENCODERS}")
    if head not in ARM_HEADS:
        raise ValueError(f"arm policy_head {head!r} is not implemented; use {ARM_HEADS}")
    return LoopGateMoE(K=K, d=d, layers=layers, encoder=enc,
                       gated=(head == "loop_gate_moe"))


def _run_reference(cfg: dict, env_factory, seeds: list[int]) -> list[ArmResult]:
    """R0: run MILP/SA reference on the frozen scenarios."""
    from dnr.audit.heuristic_ref import audit_reference
    from dnr.io.csv_canonical import validate_and_load
    from dnr.schema.graph import build_graph_data
    from dnr.schema.loops import find_fundamental_loops
    from dnr.training.eval_suite import FROZEN_SUITE

    results = []
    for seed in seeds:
        t0 = time.perf_counter()
        gaps = []
        for axis, scenarios in FROZEN_SUITE.items():
            for sc in scenarios:
                env = env_factory(sc["network"], sc["profile_scale"], sc["seed"])
                g = env.g0
                tables, _ = validate_and_load(
                    ROOT / "data" / sc["network"])
                loops = find_fundamental_loops(g)
                ref = audit_reference(g, tables, loops,
                                      sa_budget=cfg.get("sa_budget", 1000),
                                      seed=seed)
                baseline = env.baseline.P_loss_kw
                gap = max(0.0, (ref.P_loss_kw - baseline) / baseline
                           if baseline > 0 else 0.0)
                gaps.append(gap)
        results.append(ArmResult(
            arm="R0", seed=seed,
            overall=float(np.mean(gaps)),
            train_wall_s=time.perf_counter() - t0,
            encoder="none", policy_head="none", algorithm="reference"))
    return results


def run_arm(arm: str, seeds: list[int] | None = None,
            env_factory=None, iters: int = 100) -> list[ArmResult]:
    """Run one ablation arm over all seeds; return per-seed ArmResult list."""
    cfg = _load_arm_cfg(arm)
    seeds = seeds or cfg.get("budget", {}).get("seeds", [0, 1, 2, 3, 4])
    eval_budget = cfg.get("budget", {}).get("eval_budget", 100)

    if env_factory is None:
        env_factory = _default_env_factory(cfg)

    if arm == "R0":
        return _run_reference(cfg, env_factory, seeds)

    from dnr.report.profiler import COUNTERS, AblationCost, record_ablation_cost
    from dnr.training.eval_suite import run_eval_suite, eval_summary, archive_update
    from dnr.training.train_loop import train_full
    import torch

    algorithm = cfg.get("algorithm", "ppo")
    if algorithm != "ppo":
        # B1/B2 name DQN, which is not implemented. Running them with PPO
        # would present a different algorithm under the DQN label.
        raise NotImplementedError(
            f"arm {arm}: algorithm {algorithm!r} is not implemented (only 'ppo')")

    results = []
    for seed in seeds:
        torch.manual_seed(seed)
        # training seed range is disjoint from the frozen suite seeds (0-42),
        # so no evaluation scenario is also a training scenario
        env = env_factory("ieee33", 1.0, 1000 + seed)
        K = env.g0.n_ties
        policy = _build_policy(cfg, K)
        if policy is None:
            continue
        params = sum(p.numel() for p in policy.parameters())
        COUNTERS.reset()
        tracemalloc.start()
        t0 = time.perf_counter()
        bc_on = cfg.get("bc_warmstart", False)
        history = train_full(env, policy,
                              bc_warmstart=bool(cfg.get("bc_warmstart", False)),
                              iterations=iters,
                              steps_per_iter=max(1, eval_budget // 10),
                              lr=1e-3, epochs=3, seed=seed,
                              arm=arm, log_every=0,
                              env_factory=lambda n, s, sd: env_factory(n, s, sd))
        train_wall = time.perf_counter() - t0
        _, py_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        counters = COUNTERS.snapshot()
        eval_res = run_eval_suite(policy, env_factory, policy_version=seed)
        summary = eval_summary(eval_res)
        # Fix 3: use gap_to_reference (relative fraction), not raw kW.
        # r.gap_to_reference is None when no SA reference was available;
        # fall back to normalised loss only in that case.
        axis_gaps = {}
        for ax in ("in_distribution", "out_of_distribution",
                   "transfer", "reference"):
            vals = [r.gap_to_reference for r in eval_res
                    if r.axis == ax and r.gap_to_reference is not None]
            if not vals:  # reference map not available → use raw loss
                vals = [r.P_loss_kw for r in eval_res if r.axis == ax]
            axis_gaps[ax] = float(np.mean(vals)) if vals else 0.0
        cost = AblationCost(arm=arm, seed=seed,
                             env_steps=counters["env_steps"],
                             solver_calls=counters["solver_calls"],
                             ppo_updates=counters["ppo_updates"],
                             parameters=params,
                             train_wall_s=train_wall,
                             peak_mem_mb=py_peak / 1e6)
        cost.estimate_energy()
        record_ablation_cost(cost)
        ar = ArmResult(
            arm=arm, seed=seed,
            in_distribution=axis_gaps.get("in_distribution", 0.0),
            out_of_distribution=axis_gaps.get("out_of_distribution", 0.0),
            transfer=axis_gaps.get("transfer", 0.0),
            reference=axis_gaps.get("reference", 0.0),
            overall=summary["overall"],
            env_steps=counters["env_steps"],
            solver_calls=counters["solver_calls"],
            train_wall_s=train_wall,
            peak_mem_mb=py_peak / 1e6,
            parameters=params,
            encoder=cfg.get("encoder", ""),
            policy_head=cfg.get("policy_head", ""),
            algorithm=cfg.get("algorithm", ""))
        results.append(ar)
        ABLATION_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(ABLATION_RESULTS_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(ar)) + "\n")
    return results


def compare_arms(arm_a: str, arm_b: str,
                 results: dict[str, list[ArmResult]]) -> dict:
    """Bootstrap CI comparison of two arms on the overall gap.

    Returns whether the difference survives CI overlap (Concept C18).
    Only differences surviving CI overlap are claimed.
    """
    vals_a = [r.overall for r in results.get(arm_a, [])]
    vals_b = [r.overall for r in results.get(arm_b, [])]
    if not vals_a or not vals_b:
        return {"arms": f"{arm_a}_vs_{arm_b}", "result": "insufficient_data"}
    ci_a = _bootstrap_ci(vals_a)
    ci_b = _bootstrap_ci(vals_b)
    overlap = ci_a.overlaps(ci_b)
    diff = ci_a.mean - ci_b.mean
    return {
        "arms": f"{arm_a}_vs_{arm_b}",
        "diff_mean": round(diff, 4),
        f"{arm_a}_ci": (round(ci_a.ci_low, 4), round(ci_a.ci_high, 4)),
        f"{arm_b}_ci": (round(ci_b.ci_low, 4), round(ci_b.ci_high, 4)),
        "ci_overlap": overlap,
        "claimable": not overlap,
        "interpretation": (
            f"{arm_a} better by {abs(diff):.4f} (CI non-overlapping, claimable)"
            if not overlap and diff < 0 else
            f"{arm_b} better by {abs(diff):.4f} (CI non-overlapping, claimable)"
            if not overlap and diff > 0 else
            "no significant difference (CIs overlap)"),
    }


def ablation_summary(results: dict[str, list[ArmResult]]) -> dict:
    """Full ablation summary: per-arm CI + all comparison pairs."""
    summary = {}
    for arm, res_list in results.items():
        if not res_list:
            continue
        vals = [r.overall for r in res_list]
        ci = _bootstrap_ci(vals)
        summary[arm] = {
            "mean_overall": round(ci.mean, 4),
            "ci_95": (round(ci.ci_low, 4), round(ci.ci_high, 4)),
            "n_seeds": ci.n_seeds,
            "mean_train_wall_s": round(
                float(np.mean([r.train_wall_s for r in res_list])), 1),
            "mean_peak_mem_mb": round(
                float(np.mean([r.peak_mem_mb for r in res_list])), 1),
        }
    comparisons = []
    for a, b in [("A3", "A2"), ("A2", "A1"), ("A3", "B1"), ("A3", "B2")]:
        if a in results and b in results:
            comparisons.append(compare_arms(a, b, results))
    return {"per_arm": summary, "comparisons": comparisons}


def _default_env_factory(cfg: dict):
    def factory(network_id, profile_scale, seed):
        from dnr.env.graph_env import GraphDNREnv, RewardWeights
        from dnr.io.csv_canonical import validate_and_load
        from dnr.schema.graph import build_graph_data
        from dnr.solvers.bfs_balanced import BFSSweepSolver
        rw = cfg.get("reward_weights", {})
        tables, meta = validate_and_load(ROOT / "data" / network_id)
        g = build_graph_data(tables, meta)
        e = GraphDNREnv(g, BFSSweepSolver(),
                        weights=RewardWeights(
                            w_loss=rw.get("w_loss", 1.0),
                            w_vmin=rw.get("w_vmin", 5.0),
                            w_band=rw.get("w_band", 0.5),
                            c_switch=rw.get("c_switch", 0.01)),
                        max_steps=10, patience=3,
                        profile_scale=profile_scale, seed=seed)
        e.reset()
        return e
    return factory
