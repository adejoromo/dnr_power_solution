"""GraphDNREnv tests (ALG 7-8) on the 33-bus fixture.

Expected: baseline ~202.5 kW, K=5 open ties; feasible action count equals
the sum of cycle path lengths (9+6+14+20+10 = 59); a valid exchange keeps
radiality; reward components mirror solver deltas; patience/max_steps
termination; invalid actions leave the state unchanged.
"""
from pathlib import Path

import numpy as np
import pytest

from dnr.env.graph_env import (GraphDNREnv, RewardWeights, Scenario)
from dnr.io.csv_canonical import validate_and_load
from dnr.schema.graph import build_graph_data
from dnr.solvers.base import topological_checks
from dnr.solvers.bfs_balanced import BFSSweepSolver

DATA = Path(__file__).parent.parent / "data" / "ieee33"


@pytest.fixture(scope="module")
def env():
    tables, meta = validate_and_load(DATA)
    g = build_graph_data(tables, meta)
    e = GraphDNREnv(g, BFSSweepSolver(), max_steps=15, patience=3)
    e.reset()
    return e


def _bus_pair(g, e):
    return {int(g.bus_ids[int(g.edge_index[0, e])]),
            int(g.bus_ids[int(g.edge_index[1, e])])}


# ---------------------------------------------------------------- ALG 7

def test_reset_baseline(env):
    assert env.baseline.valid and env.baseline.converged
    assert 200.0 < env.baseline.P_loss_kw < 220.0
    assert env.band == (0.95, 1.05)          # single source of truth
    assert len(env._open_branches()) == 5


def test_feasible_action_count(env):
    """Cycle sizes: 9 + 6 + 14 + 20 + 10 = 59 exchange pairs."""
    actions = env.feasible_actions()
    assert len(actions) == 59
    ties = {a[0] for a in actions}
    assert len(ties) == 5                     # one per open tie


def test_observation_carries_voltages(env):
    obs = env.observation()
    assert obs.node_feats.shape == (33, 4)
    assert (obs.node_feats[:, 0] > 0.9).all() and (obs.node_feats[:, 0] <= 1.0).all()
    assert obs.node_feats[:, 0].min() == pytest.approx(env.sol.v_min, abs=1e-9)


def test_profile_scaling_changes_baseline():
    tables, meta = validate_and_load(DATA)
    g = build_graph_data(tables, meta)
    e = GraphDNREnv(g, BFSSweepSolver(), profile_scale=0.5)
    e.reset()
    half = e.baseline.P_loss_kw
    e2 = GraphDNREnv(g, BFSSweepSolver(), profile_scale=1.0)
    e2.reset()
    full = e2.baseline.P_loss_kw
    assert half < full * 0.5          # losses fall faster than linearly with load


# ---------------------------------------------------------------- ALG 8

def test_valid_exchange_keeps_radiality_and_updates_state(env):
    # tie 34 (9-15): cycle = 6 branches; exchange opens the last one
    tie = next(e for e in env.g.tie_mask if _bus_pair(env.g, e) == {9, 15})
    cycle = env._cycle_edges(tie)
    assert len(cycle) == 6
    prev = env.status.copy()
    r = env.step((tie, cycle[0]))
    assert not r.info.get("invalid")
    assert topological_checks(env.g, env.status)[0]
    assert env.status[tie] == 1 and env.status[cycle[0]] == 0
    assert np.count_nonzero(env.status) == 32         # still N-1 closed
    assert (env.status != prev).sum() == 2            # exactly one pair swapped


def test_reward_mirrors_solver_delta(env):
    before_loss, before_vmin = env.sol.P_loss_kw, env.sol.v_min
    tie = env._open_branches()[0]
    cycle = env._cycle_edges(tie)
    r = env.step((tie, cycle[0]))
    w = env.w
    d_loss = (before_loss - r.info["P_loss_kw"]) / max(env.baseline.P_loss_kw, 1e-9)
    d_vmin = r.info["v_min"] - before_vmin
    expected = w.w_loss * d_loss + w.w_vmin * d_vmin \
        + w.w_band * r.info["band_frac"] - w.c_switch
    assert r.reward == pytest.approx(expected, rel=1e-9)


def test_invalid_action_leaves_state_unchanged(env):
    status_before = env.status.copy()
    sol_before = env.sol.P_loss_kw
    steps_before = env.step_count
    r = env.step((env.g.tie_mask[0], 0))     # branch 0 not on that tie's cycle
    assert r.info.get("invalid")
    assert r.reward == env.w.r_invalid
    assert np.array_equal(env.status, status_before)
    assert env.sol.P_loss_kw == sol_before
    assert env.step_count == steps_before    # invalid actions are never counted


def test_patience_termination():
    """Loss-based stall rule: consecutive loss-worsening steps end the episode."""
    tables, meta = validate_and_load(DATA)
    g = build_graph_data(tables, meta)
    env = GraphDNREnv(g, BFSSweepSolver(), max_steps=15, patience=2)
    env.reset()
    # repeatedly take the WORST feasible exchange (maximises loss)
    done, steps, worsening = False, 0, 0
    while not done and steps < 10:
        best_worst, worst_loss = None, -1e18
        since_before = env.steps_since_improvement
        for a in env.feasible_actions():
            r = env.step(a)
            if r.info.get("invalid"):
                continue
            if r.info["P_loss_kw"] > worst_loss:
                worst_loss, best_worst = r.info["P_loss_kw"], a
            # revert trial (both counters)
            t_, o_ = a
            env.status[t_] = 0; env.status[o_] = 1
            env.g.status = env.status
            env.sol = env.solver.solve(env.g, env.status)
            env.step_count -= 1
            env.steps_since_improvement -= 1
        env.steps_since_improvement = since_before
        if best_worst is None:
            break
        prev_loss = env.sol.P_loss_kw
        r = env.step(best_worst)
        if r.info["P_loss_kw"] > prev_loss:
            worsening += 1
        else:
            worsening = 0
        steps += 1
        done = r.done
    # episode must end, and the stall must have come from worsening steps
    assert done
    assert worsening >= 2 or steps >= env.max_steps


def test_visited_configs_archived(env):
    assert len(env.visited) >= 1
    v = env.visited[-1]
    assert "P_loss_kw" in v and "status" in v
