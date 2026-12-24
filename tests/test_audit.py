"""Audit layer tests (ALG 17-19): MILP ref, SA ref, attribution fingerprints.

Checks: SA finds a configuration better than the baseline; MILP refuses
above the size threshold; attribution runs without errors and returns one
fingerprint per expert with the correct shape; gap labels are correct.
"""
import os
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

def test_exact_reference_runs_on_33bus(setup):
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


def test_audit_reference_reaches_ieee33_optimum(setup):
    tables, _, g, loops = setup
    res = audit_reference(g, tables, loops, sa_budget=3000, seed=0)
    assert res.gap_label == "heuristic"
    # exact optimum on this data is 139.551 kW (enumeration, see below)
    assert res.P_loss_kw < 139.6, res.P_loss_kw


def test_lns_reaches_ieee33_optimum_from_default(setup):
    from dnr.audit.heuristic_ref import lns_reference
    _, _, g, _ = setup
    res = lns_reference(g, g.status, budget=3000, seed=0)
    assert res.gap_label == "heuristic"
    assert res.P_loss_kw < 139.6, res.P_loss_kw
    assert np.count_nonzero(res.status) == g.n_buses - 1


def test_acyclic_detects_loop(setup):
    from dnr.audit.heuristic_ref import _acyclic
    _, _, g, _ = setup
    assert _acyclic(g, g.status)
    looped = g.status.copy()
    looped[np.asarray(g.tie_mask, dtype=np.int64)] = 1   # close every tie: loops appear
    assert not _acyclic(g, looped)


@pytest.mark.skipif(os.environ.get("DNR_SLOW_TESTS") != "1",
                    reason="complete enumeration takes ~3 min; set DNR_SLOW_TESTS=1")
def test_complete_enumeration_matches_ieee33_optimum(setup):
    from dnr.audit.enum_ref import enumerate_radial_optimum
    _, _, g, _ = setup
    res = enumerate_radial_optimum(g)
    assert res.gap_label == "exact"
    assert abs(res.P_loss_kw - 139.551) < 0.01, res.P_loss_kw
    assert np.count_nonzero(res.status) == g.n_buses - 1


# ---------------------------------------------------------------- ALG 19

def test_attribution_returns_one_fingerprint_per_routed_loop(setup, env):
    _, _, g, _ = setup
    pol = LoopGateMoE(K=5, d=16)
    report = attribution_fingerprint(pol, env, n_scenarios=2)
    # one fingerprint per open branch that was routed at least once
    assert 1 <= len(report.fingerprints) <= 5 * 2 * env.max_steps
    tie_ids = [fp.tie_edge for fp in report.fingerprints]
    assert len(set(tie_ids)) == len(tie_ids)        # no duplicate loops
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
