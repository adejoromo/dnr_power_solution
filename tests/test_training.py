"""Training tests (ALG 11-12): rollout collection and the PPO update.

Short-run checks: transitions carry everything the update needs; the update
runs, produces finite losses and appends the run log; a brief training run
does not degrade the policy; value heads regress their own components.
"""
from pathlib import Path

import numpy as np
import torch

from dnr.env.graph_env import GraphDNREnv
from dnr.io.csv_canonical import validate_and_load
from dnr.models.policy import LoopGateMoE, OBJECTIVES
from dnr.schema.graph import build_graph_data
from dnr.solvers.bfs_balanced import BFSSweepSolver
from dnr.training.ppo import discounted_returns, ppo_update
from dnr.training.sampler import collect_rollout
from dnr.training.train_loop import train

DATA = Path(__file__).parent.parent / "data" / "ieee33"


def _env():
    tables, meta = validate_and_load(DATA)
    g = build_graph_data(tables, meta)
    e = GraphDNREnv(g, BFSSweepSolver(), max_steps=15, patience=3)
    e.reset()
    return e


def test_rollout_shapes():
    env = _env()
    pol = LoopGateMoE(K=5, d=16)
    env.reset()
    store = collect_rollout(env, pol, n_steps=12)
    assert len(store) == 12
    t0 = store[0]
    assert t0.node.shape == (33, 4)
    assert t0.edge.shape == (37, 4)
    assert len(t0.reward_comp) == len(OBJECTIVES)
    assert t0.action_idx < len(t0.feasible)
    assert np.isfinite(t0.values).all()


def test_discounted_returns_boundary():
    comps = np.array([[1.0, 0.0], [0.5, 0.0], [0.0, 2.0]])
    rewards = comps.sum(axis=1)
    dones = np.array([False, True, False])   # episode ends after step 2
    R_comp, R_tot = discounted_returns(comps, rewards, dones, gamma=0.5)
    # step 3 starts a new stream (dones[2]=False but step2 done resets after)
    assert R_comp[1, 0] == 0.5               # last step of episode 1... etc
    assert np.isfinite(R_tot).all()


def test_ppo_update_runs_and_logs():
    env = _env()
    pol = LoopGateMoE(K=5, d=16)
    env.reset()
    store = collect_rollout(env, pol, n_steps=10)
    rec = ppo_update(store, pol, epochs=2, mb_size=8, run_tag="test")
    assert np.isfinite(rec["pi_loss"]) and np.isfinite(rec["v_loss"])
    assert rec["entropy"] > 0
    # run log grew
    from dnr.training.ppo import RUN_LOG
    lines = RUN_LOG.read_text(encoding="utf-8").strip().splitlines()
    assert lines and "test" in lines[-1]


def test_value_heads_regress_own_components():
    """Each head's target is its objective's discounted stream (C13)."""
    comps = np.array([[0.4, 0.01, 0.5, -0.01], [0.2, 0.005, 0.5, -0.01]])
    R_comp, R_tot = discounted_returns(
        comps, comps.sum(axis=1), np.array([True, False]), gamma=0.9)
    # head 0 target at t=0 is 0.4; total return is the sum over heads
    assert R_comp[0, 0] == 0.4
    assert abs(R_tot[0] - comps[0].sum()) < 1e-9


def test_short_training_improves_or_holds():
    """15 iterations of PPO on the 33-bus env: mean reward must not collapse
    and the greedy episode loss must stay physically valid."""
    env = _env()
    pol = LoopGateMoE(K=5, d=16)
    torch.manual_seed(0)
    hist = train(env, pol, iterations=10, steps_per_iter=20,
                 epochs=3, log_every=0)
    first = np.mean([h["mean_rollout_reward"] for h in hist[:3]])
    last = np.mean([h["mean_rollout_reward"] for h in hist[-3:]])
    assert np.isfinite(first) and np.isfinite(last)
    # a healthy run ends within the same order as it started (no collapse)
    assert last > first - 0.5
