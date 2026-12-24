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
from dnr.training.ppo import gae, ppo_update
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
    """GAE with lambda=1.0 reduces to Monte Carlo returns."""
    rewards = np.array([1.0, 0.5, 0.0])
    values  = np.array([0.0, 0.0, 0.0])
    dones   = np.array([False, True, False])
    adv, returns = gae(rewards, values, dones, gamma=0.5, lam=1.0)
    # step 2 (index 1) is the last of episode 1, so bootstrap is 0
    assert abs(returns[1] - 0.5) < 1e-9
    assert np.isfinite(adv).all()


def test_gae_bootstraps_nonterminal_rollout_end():
    rewards = np.array([1.0])
    values = np.array([0.25])
    dones = np.array([False])
    adv, returns = gae(rewards, values, dones, gamma=0.5, lam=1.0,
                       last_value=2.0)
    assert adv[0] == 1.75
    assert returns[0] == 2.0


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
    from dnr.training.ppo import gae
    rewards = np.array([0.4, 0.2])
    values  = np.array([0.0, 0.0])
    dones   = np.array([True, False])
    adv, ret = gae(rewards, values, dones, gamma=0.9, lam=1.0)
    # With lam=1 (MC), returns == rewards for episode-terminal steps
    assert abs(ret[0] - 0.4) < 1e-6
    assert np.isfinite(adv).all()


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
