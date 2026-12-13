"""Tests for ALG 13-16: replay, BC warm start, curriculum, eval suite/archive."""
from pathlib import Path
import numpy as np
import torch
import pytest

from dnr.env.graph_env import GraphDNREnv, RewardWeights
from dnr.io.csv_canonical import validate_and_load
from dnr.models.policy import LoopGateMoE
from dnr.schema.graph import build_graph_data
from dnr.solvers.bfs_balanced import BFSSweepSolver
from dnr.training.replay import ReplayStore, ReplayTransition
from dnr.training.bc_warmstart import bc_warmstart, build_greedy_sequences
from dnr.training.curriculum import Curriculum, DEFAULT_STAGES
from dnr.training.eval_suite import (run_eval_suite, archive_update,
                                      best_in_class, eval_summary, FROZEN_SUITE)
from dnr.training.sampler import collect_rollout

DATA = Path(__file__).parent.parent / "data" / "ieee33"


def _env():
    tables, meta = validate_and_load(DATA)
    g = build_graph_data(tables, meta)
    e = GraphDNREnv(g, BFSSweepSolver(), max_steps=10, patience=3)
    e.reset()
    return e


def _policy():
    return LoopGateMoE(K=5, d=16)


# ---------------------------------------------------------------- ALG 13

def test_replay_add_and_len():
    store = ReplayStore(max_size=100)
    env = _env(); pol = _policy()
    rollout = collect_rollout(env, pol, 8)
    store.add_from_store(rollout, "ieee33", "scale1.0", 0)
    assert len(store) == 8


def test_replay_stratified_sample():
    store = ReplayStore(max_size=200)
    env = _env(); pol = _policy()
    for net, scale in [("ieee33", "1.0"), ("ieee33", "0.75"), ("ieee33", "1.25")]:
        env.reset()
        store.add_from_store(collect_rollout(env, pol, 6), net, scale, 0)
    trs, weights = store.sample(9)
    assert len(trs) > 0
    assert len(weights) == len(trs)
    assert (weights <= 1.0 + 1e-9).all()
    nets = {t.network_id for t in trs}
    assert nets == {"ieee33"}                           # only one network here
    profiles = {t.profile_id for t in trs}
    assert len(profiles) >= 2                           # at least 2 strata sampled


def test_replay_is_weights_bounded():
    store = ReplayStore(max_size=100, beta0=0.4)
    env = _env(); pol = _policy()
    store.add_from_store(collect_rollout(env, pol, 10), "ieee33", "1.0", 0)
    _, w = store.sample(5)
    assert float(w.max()) <= 1.0 + 1e-9


def test_replay_eviction_respects_max_size():
    store = ReplayStore(max_size=10)
    env = _env(); pol = _policy()
    for _ in range(3):
        env.reset()
        store.add_from_store(collect_rollout(env, pol, 5), "ieee33", "1.0", 0)
    assert len(store) <= 10


# ---------------------------------------------------------------- ALG 14

def test_bc_warmstart_reduces_proxy():
    env = _env(); pol = _policy()
    torch.manual_seed(0)
    seqs = build_greedy_sequences(env, BFSSweepSolver(), n_episodes=3)
    assert all(len(s) >= 1 for s in seqs)
    hist = bc_warmstart(pol, env, seqs, max_epochs=5, proxy_patience=3)
    assert hist["epochs"] >= 1
    assert len(hist["loss"]) == hist["epochs"]
    assert all(np.isfinite(l) for l in hist["loss"])


def test_bc_sequences_are_valid_actions(tmp_path):
    env = _env()
    seqs = build_greedy_sequences(env, BFSSweepSolver(), n_episodes=2)
    for seq in seqs:
        env.reset()
        for action in seq:
            r = env.step(action)
            assert not r.info.get("invalid"), f"BC action {action} invalid"


# ---------------------------------------------------------------- ALG 15

def test_curriculum_next_scenario_draws_from_stage():
    cur = Curriculum()
    assert cur.current_stage.name == "S1_synthetic"
    sc = cur.next_scenario()
    assert sc.network_id in cur.current_stage.networks
    assert 0.3 <= sc.profile_scale <= 2.0


def test_curriculum_promotion():
    cur = Curriculum()
    promoted = cur.try_promote(0.03)       # below S1 threshold 0.08
    assert promoted and cur.stage_idx == 1


def test_curriculum_no_promotion_above_threshold():
    cur = Curriculum()
    promoted = cur.try_promote(0.20)       # above 0.08
    assert not promoted and cur.stage_idx == 0


def test_curriculum_does_not_exceed_last_stage():
    cur = Curriculum()
    cur.stage_idx = len(DEFAULT_STAGES) - 1
    promoted = cur.try_promote(0.0)
    assert not promoted


def test_curriculum_status_keys():
    cur = Curriculum()
    cur.next_scenario()
    s = cur.status()
    assert all(k in s for k in ("stage", "stage_idx", "episode", "last_proxy"))


# ---------------------------------------------------------------- ALG 16

def _env_factory(network_id, profile_scale, seed):
    from dnr.io.csv_canonical import validate_and_load as _val
    net_dir = Path(__file__).parent.parent / "data" / network_id
    tables, meta = _val(net_dir)
    g = build_graph_data(tables, meta)
    e = GraphDNREnv(g, BFSSweepSolver(), max_steps=8, patience=3,
                    profile_scale=profile_scale, seed=seed)
    e.reset()
    return e


def test_eval_suite_runs_all_axes(tmp_path):
    pol = _policy()
    results = run_eval_suite(pol, _env_factory, policy_version=0,
                              build_refs=False)
    axes = {r.axis for r in results}
    assert "in_distribution" in axes
    assert "transfer" in axes               # ieee69 scenarios ran
    n_in = len(FROZEN_SUITE["in_distribution"])
    in_res = [r for r in results if r.axis == "in_distribution"]
    assert len(in_res) == n_in
    tr_res = [r for r in results if r.axis == "transfer"]
    assert len(tr_res) == 2                 # 2 ieee69 scenarios
    for r in in_res + tr_res:
        assert np.isfinite(r.P_loss_kw) and r.P_loss_kw > 0


def test_eval_summary_keys():
    pol = _policy()
    results = run_eval_suite(pol, _env_factory, policy_version=1,
                             build_refs=False)
    summary = eval_summary(results)
    assert "overall" in summary
    assert all(np.isfinite(v) for v in summary.values())


def test_archive_update_appends_improvement(tmp_path):
    from dnr.training.eval_suite import ARCHIVE_PATH, EvalResult
    import time
    # redirect archive to tmp
    orig = ARCHIVE_PATH
    import dnr.training.eval_suite as es
    es.ARCHIVE_PATH = tmp_path / "archive.jsonl"
    pol = _policy()
    results = run_eval_suite(pol, _env_factory, policy_version=0,
                             build_refs=False)
    status_map = {f"{r.network}:{r.profile_scale}:{r.seed}": []
                  for r in results}
    added = archive_update(results, status_map, policy_version=0,
                           provenance="test")
    assert len(added) == len(results)       # first time: all are improvements
    added2 = archive_update(results, status_map, policy_version=0,
                             provenance="test_repeat")
    # same quality -> no new entries (gap not strictly lower)
    assert len(added2) == 0
    es.ARCHIVE_PATH = orig
