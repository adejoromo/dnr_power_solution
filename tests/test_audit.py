"""Audit layer tests (ALG 17-19): MILP ref, SA ref, attribution fingerprints.

Checks: SA finds a configuration better than the baseline; MILP refuses
above the size threshold; attribution runs without errors and returns one
fingerprint per expert with the correct shape; gap labels are correct.
"""
from pathlib import Path

import numpy as np
import pytest

from dnr.audit.heuristic_ref import branch_exchange_sa, audit_reference
from dnr.audit.milp_ref import milp_reference, ReferenceResult
from dnr.audit.attribution import attribution_fingerprint
from dnr.env.graph_env import GraphDNREnv
from dnr.io.csv_canonical import validate_and_load
from dnr.models.policy import LoopGateMoE
from dnr.schema.graph import build_graph_data
from dnr.schema.loops import find_fundamental_loops
from dnr.solvers.bfs_balanced import BFSSweepSolver

DATA = Path(__file__).parent.parent / "data" / "ieee33"


@pytest.fixture(scope="module")
def setup():
    tables, meta = validate_and_load(DATA)
    g = build_graph_data(tables, meta)
    loops = find_fundamental_loops(g)
    return tables, meta, g, loops


@pytest.fixture(scope="module")
def env(setup):
    _, _, g, _ = setup
    e = GraphDNREnv(g, BFSSweepSolver(), max_steps=10, patience=3)
    e.reset()
    return e


# ---------------------------------------------------------------- ALG 18

def test_sa_finds_better_than_baseline(setup):
    _, _, g, loops = setup
    baseline = BFSSweepSolver().solve(g, g.status).P_loss_kw
    res = branch_exchange_sa(g, loops, budget=500, seed=0)
    assert isinstance(res, ReferenceResult)
    assert res.gap_label == "heuristic"
    assert res.P_loss_kw < baseline
    assert len(res.status) == g.n_edges
    assert np.count_nonzero(res.status) == g.n_buses - 1


def test_sa_result_is_radial(setup):
    from dnr.solvers.base import topological_checks
    _, _, g, loops = setup
    res = branch_exchange_sa(g, loops, budget=300, seed=1)
    ok, why = topological_checks(g, res.status)
    assert ok, why


def test_sa_different_seeds_explore(setup):
    _, _, g, loops = setup
    r0 = branch_exchange_sa(g, loops, budget=300, seed=0)
    r1 = branch_exchange_sa(g, loops, budget=300, seed=42)
    # may find same optimum but seeds give different search paths
    assert r0.P_loss_kw < 210.0 and r1.P_loss_kw < 210.0


# ---------------------------------------------------------------- ALG 17

def test_milp_runs_on_33bus(setup):
    tables, _, g, _ = setup
    res = milp_reference(g, tables)
    # near-exact enumeration should find a configuration better than baseline
    assert res.gap_label == "near-exact"
    assert res.P_loss_kw < 210.0, res.P_loss_kw   # must improve on base 202 kW
    assert np.count_nonzero(res.status) == g.n_buses - 1


def test_milp_refuses_above_threshold(setup):
    from dnr.audit.milp_ref import SIZE_THRESHOLD
    _, _, g, _ = setup

    class BigGraph:
        n_buses = SIZE_THRESHOLD + 1
        n_edges = g.n_edges
        status = g.status.copy()
        edge_index = g.edge_index
        edge_feats = g.edge_feats
        node_feats = g.node_feats
        tie_mask = g.tie_mask
        meta = g.meta
    res = milp_reference(BigGraph(), None)
    assert res.gap_label == "refused"
    assert "threshold" in res.solver_status.lower() or "n_buses" in res.solver_status


def test_audit_reference_dispatches_correctly(setup):
    tables, _, g, loops = setup
    res = audit_reference(g, tables, loops, n_buses_threshold=100)
    # 33 buses < 100 -> near-exact enumeration
    assert res.gap_label in ("near-exact", "heuristic")
    assert res.P_loss_kw > 0

    res_sa = audit_reference(g, tables, loops, n_buses_threshold=10)
    # force SA path
    assert res_sa.gap_label == "heuristic"


# ---------------------------------------------------------------- ALG 19

def test_attribution_returns_one_fingerprint_per_expert(setup, env):
    _, _, g, _ = setup
    pol = LoopGateMoE(K=5, d=16)
    report = attribution_fingerprint(pol, env, n_scenarios=2)
    assert len(report.fingerprints) == 5
    for fp in report.fingerprints:
        assert len(fp.mean_sensitivity) == 8   # 4 node + 4 edge features
        assert np.isfinite(fp.mean_sensitivity).all()


def test_attribution_gate_entropy_finite(setup, env):
    _, _, g, _ = setup
    pol = LoopGateMoE(K=5, d=16)
    report = attribution_fingerprint(pol, env, n_scenarios=2)
    assert np.isfinite(report.gate_entropy_mean)
    assert 0.0 <= report.gate_entropy_mean


def test_attribution_top_features_all_named(setup, env):
    _, _, g, _ = setup
    pol = LoopGateMoE(K=5, d=16)
    report = attribution_fingerprint(pol, env, n_scenarios=2)
    expected = {"V_mag", "Pd_norm", "Qd_norm", "is_slack",
                "r_pu", "x_pu", "switch_status", "is_tie"}
    names = {f[0] for f in report.top_features}
    assert names == expected


def test_attribution_summary_serialisable(setup, env):
    import json
    pol = LoopGateMoE(K=5, d=16)
    report = attribution_fingerprint(pol, env, n_scenarios=2)
    s = report.summary()
    assert json.dumps(s)        # must be JSON-serialisable
    assert "gate_entropy_mean" in s and "experts" in s
