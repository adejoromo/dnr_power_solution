"""ALG 28 tests: arm config loading, bootstrap CI, comparison logic.

We do NOT run full training here (that is for scripts/run_ablation.py).
Tests cover: arm YAML loading, CI computation, CI overlap/non-overlap,
compare_arms returns correct claimable flag, ablation_summary keys,
arm runner produces ArmResult objects with correct arm/seed fields.
"""
from pathlib import Path
import numpy as np
import pytest

from dnr.training.ablation import (
    _bootstrap_ci, _load_arm_cfg, compare_arms, ablation_summary,
    ArmResult, run_arm
)

ARMS_DIR = Path(__file__).parent.parent / "configs" / "arms"


@pytest.fixture(autouse=True)
def _isolate_report_logs(tmp_path, monkeypatch):
    """Send every log the training code writes to a temp dir.

    Without this the tests append to reports/replay_store.jsonl and the other
    run logs; the replay store is reloaded and rewritten on each run, so the
    suite slowed down with every test run.
    """
    import dnr.report.profiler as prof
    import dnr.training.ablation as abl
    import dnr.training.eval_suite as ev
    import dnr.training.ppo as ppo
    import dnr.training.replay as rp
    monkeypatch.setattr(rp, "REPLAY_PATH", tmp_path / "replay.jsonl")
    monkeypatch.setattr(ev, "EVAL_LOG_PATH", tmp_path / "eval_log.jsonl")
    monkeypatch.setattr(ev, "ARCHIVE_PATH", tmp_path / "archive.jsonl")
    monkeypatch.setattr(ppo, "RUN_LOG", tmp_path / "run_log.jsonl")
    monkeypatch.setattr(abl, "ABLATION_RESULTS_PATH", tmp_path / "ablation.jsonl")
    monkeypatch.setattr(prof, "LOG_PATH", tmp_path / "complexity.jsonl")
    monkeypatch.setattr(prof, "EFFORT_LOG_PATH", tmp_path / "effort.jsonl")
    monkeypatch.setattr(prof, "COST_LOG_PATH", tmp_path / "cost.jsonl")


# ---------------------------------------------------------------- config

def test_all_arm_yamls_loadable():
    for arm in ("A1", "A2", "A3", "B1", "B2", "R0"):
        cfg = _load_arm_cfg(arm)
        assert "encoder" in cfg
        assert "algorithm" in cfg


def test_a3_has_moe_head():
    cfg = _load_arm_cfg("A3")
    assert cfg["policy_head"] == "loop_gate_moe"
    assert cfg["coupling_mask"] in ("on", True, "true")
    assert cfg["experts"] == "n_tie"


def test_r0_has_no_learning():
    cfg = _load_arm_cfg("R0")
    assert cfg["algorithm"] == "reference"
    assert cfg["encoder"] == "none"


def test_budget_equal_across_arms():
    """All learning arms must have identical env_steps (Concept C18)."""
    steps = {}
    for arm in ("A1", "A2", "A3", "B1", "B2"):
        cfg = _load_arm_cfg(arm)
        steps[arm] = cfg.get("budget", {}).get("env_steps", 0)
    vals = list(steps.values())
    assert all(v == vals[0] for v in vals), f"unequal budgets: {steps}"


def test_seeds_at_least_5():
    for arm in ("A1", "A2", "A3"):
        cfg = _load_arm_cfg(arm)
        assert len(cfg["budget"]["seeds"]) >= 5


# ---------------------------------------------------------------- bootstrap CI

def test_ci_mean_close_to_input_mean():
    vals = [0.1, 0.2, 0.15, 0.18, 0.12]
    ci = _bootstrap_ci(vals, n_boot=500)
    assert abs(ci.mean - np.mean(vals)) < 1e-9
    assert ci.ci_low <= ci.mean <= ci.ci_high
    assert ci.n_seeds == 5


def test_ci_overlap_when_similar():
    vals_a = [0.10, 0.11, 0.12, 0.10, 0.11]
    vals_b = [0.09, 0.11, 0.10, 0.12, 0.11]
    ci_a, ci_b = _bootstrap_ci(vals_a, 500), _bootstrap_ci(vals_b, 500)
    assert ci_a.overlaps(ci_b)       # virtually identical -> overlap


def test_ci_no_overlap_when_different():
    vals_a = [0.05, 0.06, 0.05, 0.06, 0.05]
    vals_b = [0.50, 0.55, 0.52, 0.48, 0.51]
    ci_a, ci_b = _bootstrap_ci(vals_a, 500), _bootstrap_ci(vals_b, 500)
    assert not ci_a.overlaps(ci_b)
    assert not ci_b.overlaps(ci_a)


# ---------------------------------------------------------------- compare_arms

def test_compare_arms_claimable_when_no_overlap():
    results = {
        "A3": [ArmResult(arm="A3", seed=i, overall=0.05 + i*0.001)
               for i in range(5)],
        "A2": [ArmResult(arm="A2", seed=i, overall=0.30 + i*0.001)
               for i in range(5)],
    }
    cmp = compare_arms("A3", "A2", results)
    assert cmp["claimable"] is True
    assert "better" in cmp["interpretation"]


def test_compare_arms_not_claimable_when_overlap():
    results = {
        "A3": [ArmResult(arm="A3", seed=i, overall=0.10 + i*0.001)
               for i in range(5)],
        "A2": [ArmResult(arm="A2", seed=i, overall=0.10 + i*0.001)
               for i in range(5)],
    }
    cmp = compare_arms("A3", "A2", results)
    assert cmp["claimable"] is False


def test_compare_arms_missing_data():
    cmp = compare_arms("A3", "A2", {})
    assert cmp["result"] == "insufficient_data"


# ---------------------------------------------------------------- ablation_summary

def test_ablation_summary_keys():
    results = {
        "A3": [ArmResult(arm="A3", seed=i, overall=0.08) for i in range(5)],
        "A2": [ArmResult(arm="A2", seed=i, overall=0.12) for i in range(5)],
        "A1": [ArmResult(arm="A1", seed=i, overall=0.20) for i in range(5)],
    }
    s = ablation_summary(results)
    assert "per_arm" in s and "comparisons" in s
    assert "A3" in s["per_arm"]
    assert all("claimable" in c for c in s["comparisons"])


# ---------------------------------------------------------------- short arm run

def test_run_arm_a3_two_seeds_produces_results():
    """Short smoke test: 2 seeds, 5 iterations each — just checks wiring."""
    results = run_arm("A3", seeds=[0, 1], iters=1)
    assert len(results) == 2
    for r in results:
        assert r.arm == "A3"
        assert r.seed in (0, 1)
        # finite, not >= 0: the gap is relative to the SA reference, which
        # can be weaker than the policy (negative gap) at this tiny budget
        assert abs(r.overall) < float("inf")
        assert r.parameters > 0
        assert r.train_wall_s > 0


# ---------------------------------------------------------------- ALG 28 dispatch

def _arm_policy(arm, K=5):
    from dnr.training.ablation import _build_policy
    return _build_policy(_load_arm_cfg(arm), K)


def test_arm_dispatch_builds_the_policy_each_yaml_describes():
    a1 = _arm_policy("A1")
    a2 = _arm_policy("A2")
    a3 = _arm_policy("A3")
    assert a1.encoder_kind == "flat" and a1.gated is False
    assert a2.encoder_kind == "gnn" and a2.gated is False
    assert a3.encoder_kind == "gnn" and a3.gated is True
    assert _arm_policy("R0") is None
    # A1 and A2 must differ in the encoder, A2 and A3 in the head
    assert type(a1.encoder).__name__ == "FlatEncoder"
    assert type(a2.encoder).__name__ == "GNNEncoder"
    assert a2.gate is None and a3.gate is not None


def test_dense_and_flat_policies_score_every_exchange():
    import torch
    from dnr.env.graph_env import GraphDNREnv
    from dnr.io.csv_canonical import validate_and_load
    from dnr.schema.graph import build_graph_data
    from dnr.solvers.bfs_balanced import BFSSweepSolver
    tables, meta = validate_and_load(Path(__file__).parent.parent / "data" / "ieee33")
    g = build_graph_data(tables, meta)
    env = GraphDNREnv(g, BFSSweepSolver(), max_steps=5, patience=3)
    obs = env.reset()
    feas = env.feasible_actions()
    cycles = {t: env._cycle_edges(t) for t in env._open_branches()}
    for arm in ("A1", "A2"):
        pol = _arm_policy(arm, K=env.g0.n_ties)
        pol.set_solution(env.sol)
        with torch.no_grad():
            logits, values, stats = pol.forward(obs, cycles, feas)
        assert logits.shape[0] == len(feas)
        assert torch.isfinite(logits).all(), arm
        assert values.shape[-1] == 4
        assert stats["gate_routing"] == []


def test_unimplemented_algorithm_is_refused_not_silently_run():
    from dnr.training.ablation import run_arm
    with pytest.raises(NotImplementedError, match="dqn"):
        run_arm("B1", seeds=[0], iters=1)


def test_unknown_head_or_encoder_is_rejected():
    from dnr.training.ablation import _build_policy
    with pytest.raises(ValueError):
        _build_policy({"encoder": "gnn", "policy_head": "transformer"}, 5)
    with pytest.raises(ValueError):
        _build_policy({"encoder": "rnn", "policy_head": "dense"}, 5)
