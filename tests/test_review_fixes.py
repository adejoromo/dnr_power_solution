"""Regression tests for the review findings fixed against the reference.

- ALG 4: the sweep solves the sending-end branch equations (solver).
- ALG 10: expert slots are fixed per network; closed ties do not shift them.
- ALG 12: PPO re-evaluates each transition with the solution it was taken under.
- ALG 15/16: training never uses a held-out (transfer) network.
"""
from pathlib import Path

import numpy as np
import torch

from dnr.env.graph_env import GraphDNREnv
from dnr.io.csv_canonical import validate_and_load
from dnr.models.policy import LoopGateMoE
from dnr.schema.graph import build_graph_data
from dnr.solvers.bfs_balanced import BFSSweepSolver
from dnr.training.curriculum import DEFAULT_STAGES, HELD_OUT_NETWORKS
from dnr.training.ppo import _ObsView, _sol_view
from dnr.training.sampler import collect_rollout

DATA = Path(__file__).parent.parent / "data" / "ieee33"


def _env():
    tables, meta = validate_and_load(DATA)
    g = build_graph_data(tables, meta)
    e = GraphDNREnv(g, BFSSweepSolver(), max_steps=15, patience=3)
    e.reset()
    return e


# ---------------------------------------------------------------- ALG 4

def test_sweep_solves_branch_equations_and_known_loss():
    env = _env()
    sol = BFSSweepSolver().solve(env.g, env.g.status)
    assert sol.converged
    z = env.g.edge_feats[:, 0] + 1j * env.g.edge_feats[:, 1]
    worst = 0.0
    for e in range(env.g.n_edges):
        if env.g.status[e] != 1 or abs(sol.S_flow[e]) == 0:
            continue
        a, b = int(env.g.edge_index[0, e]), int(env.g.edge_index[1, e])
        I = np.conj(sol.S_flow[e] / sol.V[a])          # sending-end (ALG 4 step 12)
        worst = max(worst, abs(sol.V[b] - (sol.V[a] - z[e] * I)))
    assert worst < 1e-8
    # Baran-Wu 33-bus base case: about 202.7 kW loss, v_min about 0.913 pu
    assert abs(sol.P_loss_kw - 202.7) < 0.5
    assert abs(sol.v_min - 0.913) < 0.002


# ---------------------------------------------------------------- ALG 10

def test_policy_scores_regular_branch_exchanges():
    """Action space: a regular (non-tie) branch can be closed once a tie opens.

    After one real exchange, the open set holds a regular branch; the policy
    must score every feasible exchange, including the ones that close it.
    """
    env = _env()
    policy = LoopGateMoE(K=env.g0.n_ties)
    feasible0 = env.feasible_actions()
    r = env.step(feasible0[0])
    obs2 = r.observation
    is_tie = env.g0.is_tie
    open_now = env._open_branches()
    assert any(is_tie[t] == 0 for t in open_now), "no regular branch became open"

    cycles2 = {t: env._cycle_edges(t) for t in open_now}
    feasible2 = env.feasible_actions()
    assert any(is_tie[t] == 0 for t, _ in feasible2)
    policy.set_solution(env.sol)
    logits, _, stats2 = policy.forward(obs2, cycles2, feasible2)
    assert logits.shape[0] == len(feasible2)
    assert torch.isfinite(logits).all()
    routing2 = np.asarray(stats2["gate_routing"])
    assert len(routing2) == len(open_now)          # one routing weight per open branch
    assert abs(routing2.sum() - 1.0) < 1e-5        # softmax over the open set


# ---------------------------------------------------------------- ALG 12

def test_stored_transition_reproduces_rollout_logprob():
    """PPO must re-evaluate a step with the solution it was taken under.

    If the update used a stale solution, the re-evaluated log-prob would
    differ from the log-prob recorded at rollout time, which makes the
    importance ratio wrong from the first epoch.
    """
    torch.manual_seed(0)
    np.random.seed(0)
    env = _env()
    policy = LoopGateMoE(K=env.g0.n_ties)
    store = collect_rollout(env, policy, n_steps=8)
    assert len(store) >= 4
    checked = 0
    for tr in store:
        assert tr.tie_mask is not None and tr.sol_v is not None
        policy.set_solution(_sol_view(tr))
        logits, _, _ = policy.forward(_ObsView(tr), tr.cycles, tr.feasible)
        logp_new = float(torch.log_softmax(logits, dim=0)[tr.action_idx])
        assert abs(logp_new - tr.logp) < 1e-4
        checked += 1
    assert checked == len(store)


# ---------------------------------------------------------------- ALG 15 / 16

def _rt(net, prof, tag):
    from dnr.training.replay import ReplayTransition
    return ReplayTransition(
        network_id=net, profile_id=prof, policy_version=0,
        node=[], edge=[], eidx=[], cycles={}, feasible=[], action_idx=0,
        logp=0.0, reward=float(tag), reward_comp=[0.0] * 4, done=False)


def test_replay_evicts_globally_oldest_and_survives_emptied_stratum():
    from dnr.training.replay import ReplayStore
    store = ReplayStore(max_size=3)
    # A1 B2 A3 fill the buffer; B4 evicts A1; C5 evicts B2; C6 evicts A3,
    # which empties stratum A; D7 must still evict cleanly (was IndexError)
    for tr in [_rt("A", "p", 1), _rt("B", "p", 2), _rt("A", "p", 3),
               _rt("B", "p", 4), _rt("C", "p", 5), _rt("C", "p", 6),
               _rt("D", "p", 7)]:
        store.add(tr)
    assert sorted(t.reward for t in store._buf) == [5.0, 6.0, 7.0]


def test_replay_record_round_trips_voltages_and_tie_mask_through_json():
    import json
    from dataclasses import asdict
    from dnr.training.replay import ReplayStore
    env = _env()
    policy = LoopGateMoE(K=env.g0.n_ties)
    store = ReplayStore(max_size=50)
    store.add_from_store(collect_rollout(env, policy, 3), "ieee33", "scale1.0", 0)
    rec = json.loads(json.dumps(asdict(store._buf[0])))
    assert len(rec["sol_v"]) == env.g0.n_buses
    assert sorted(rec["tie_mask"]) == sorted(int(t) for t in env.g0.tie_mask)


def test_transfer_network_is_never_trained_on():
    from dnr.training.eval_suite import FROZEN_SUITE
    transfer = {sc["network"] for sc in FROZEN_SUITE["transfer"]}
    assert transfer and transfer <= HELD_OUT_NETWORKS
    for stage in DEFAULT_STAGES:
        assert not (set(stage.networks) & HELD_OUT_NETWORKS), stage.name


# ---------------------------------------------------------------- minors

def test_unknown_bus_type_is_rejected_not_silently_pq():
    import pytest
    from dnr.io.csv_canonical import _norm_type
    from dnr.schema.validate import ValidationError
    assert _norm_type("Slack") == "slack"
    assert _norm_type("") == "pq"                 # blank cell defaults to load bus
    with pytest.raises(ValidationError):
        _norm_type("slak")                        # typo must fail loudly


def test_environments_do_not_share_reward_weights():
    from dnr.env.graph_env import RewardWeights
    tables, meta = validate_and_load(DATA)
    g = build_graph_data(tables, meta)
    shared = RewardWeights()
    e1 = GraphDNREnv(g, BFSSweepSolver(), weights=shared)
    e2 = GraphDNREnv(g, BFSSweepSolver(), weights=shared)
    assert e1.w is not shared and e2.w is not shared and e1.w is not e2.w
    e1.w.c_switch = 0.5
    assert shared.c_switch == RewardWeights().c_switch
    assert e2.w.c_switch == RewardWeights().c_switch


def test_archive_skips_results_without_reference(tmp_path, monkeypatch):
    import dnr.training.eval_suite as es
    from dnr.training.eval_suite import EvalResult, archive_update
    monkeypatch.setattr(es, "ARCHIVE_PATH", tmp_path / "archive.jsonl")
    res = EvalResult(axis="in_distribution", network="ieee33", profile_scale=1.0,
                     seed=0, P_loss_kw=200.0, v_min=0.93, band_fraction=0.5,
                     switch_ops=1, gap_to_reference=None, wall_s=0.0,
                     policy_version=0, status=[1] * 37)
    added = archive_update([res], {"ieee33:1.0:0": [1] * 37}, policy_version=0)
    assert added == []                            # no raw-kW entry in a gap archive


# ---------------------------------------------------------------- upload safety

def test_upload_filenames_cannot_escape_the_job_directory():
    import pytest
    from fastapi import HTTPException
    from dnr.service.app import _safe_upload_name
    assert _safe_upload_name("bus.csv") == "bus.csv"
    assert _safe_upload_name("../../evil.csv") == "evil.csv"
    assert _safe_upload_name("..\\..\\evil.csv") == "evil.csv"
    assert _safe_upload_name("/etc/evil.csv") == "evil.csv"
    for bad in ["", ".", "..", None]:
        with pytest.raises(HTTPException):
            _safe_upload_name(bad)


# ---------------------------------------------------------------- device

def test_resolve_device_validates_and_fails_loudly(monkeypatch):
    import pytest
    from dnr.models.policy import resolve_device
    monkeypatch.delenv("DNR_DEVICE", raising=False)
    assert resolve_device() == "cpu"
    monkeypatch.setenv("DNR_DEVICE", "CPU ")
    assert resolve_device() == "cpu"
    with pytest.raises(ValueError):
        resolve_device("tpu")
    if not torch.cuda.is_available():
        # no silent fallback to CPU when cuda was asked for
        with pytest.raises(RuntimeError):
            resolve_device("cuda")


def test_policy_parameters_live_on_requested_device():
    from dnr.models.policy import LoopGateMoE
    pol = LoopGateMoE(K=3, device="cpu")
    devices = {p.device.type for p in pol.parameters()}
    assert devices == {"cpu"}


# ---------------------------------------------------------------- attribution

def test_attribution_actually_collects_gradients():
    """Gradients must reach the input features; an all-zero result passes the
    finiteness checks but means attribution silently produced nothing."""
    from dnr.audit.attribution import attribution_fingerprint
    env = _env()
    torch.manual_seed(0)
    policy = LoopGateMoE(K=env.g0.n_ties, d=16)
    report = attribution_fingerprint(policy, env, n_scenarios=2)
    routed = [fp for fp in report.fingerprints if fp.n_steps_routed > 0]
    assert routed, "no expert received any routed step"
    assert sum(fp.mean_sensitivity.sum() for fp in routed) > 0
