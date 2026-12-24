"""Solver tests (ALG 4-6): sweep oracle vs pandapower on the 33-bus fixture.

Scenario 1: the default configuration (32 closed, 5 ties open) - the
Baran-Wu base case, total load 3715 kW, known base loss ~211 kW, v_min ~0.91.
Scenario 2: one valid reconfiguration (close tie 33, open branch 18) -
lateral 19-22 is re-fed through bus 8; both backends must re-agree.
Scenario 3: an invalid configuration (island) must be rejected structurally
before any power flow runs.
"""
from pathlib import Path

import numpy as np
import pytest

from dnr.io.csv_canonical import validate_and_load
from dnr.schema.graph import build_graph_data
from dnr.solvers.base import topological_checks
from dnr.solvers.bfs_balanced import BFSSweepSolver
from dnr.solvers.pandapower_backend import PandapowerBackend
from dnr.solvers.parity import TOLERANCES, parity_check

DATA = Path(__file__).parent.parent / "data" / "ieee33"


@pytest.fixture(scope="module")
def fixture():
    tables, meta = validate_and_load(DATA)
    g = build_graph_data(tables, meta)
    return tables, meta, g


@pytest.fixture(scope="module")
def sweep(fixture):
    return BFSSweepSolver()


@pytest.fixture(scope="module")
def pp_backend(fixture):
    return PandapowerBackend()


def _reconfigured_status(g):
    """Close tie branch 33 (21-8), open branch 18 (2-19)."""
    s = g.status.copy()
    # find the tie (21,8) and the branch (2,19) in 1-based bus ids
    for e in range(g.n_edges):
        a, b = int(g.edge_index[0, e]), int(g.edge_index[1, e])
        ids = {int(g.bus_ids[a]), int(g.bus_ids[b])}
        if ids == {21, 8}:
            s[e] = 1
        if ids == {2, 19}:
            s[e] = 0
    return s


# ------------------------------------------------------------- ALG 5

def test_default_config_is_radial(fixture):
    _, _, g = fixture
    ok, why = topological_checks(g, g.status)
    assert ok, why


def test_island_rejected_before_power_flow(fixture):
    _, _, g = fixture
    s = g.status.copy()
    s[17] = 0                       # open branch 18 (2-19): lateral islands
    ok, why = topological_checks(g, s)
    assert not ok and "island" in why
    sol = BFSSweepSolver().solve(g, s)
    assert not sol.valid and not sol.converged


def test_non_radial_rejected(fixture):
    _, _, g = fixture
    s = g.status.copy()
    s[0] = 0                        # open branch 1 (1-2) without closing a tie
    ok, _ = topological_checks(g, s)
    assert not ok


# ------------------------------------------------------------- ALG 4

def test_sweep_base_case_known_values(fixture, sweep):
    _, _, g = fixture
    sol = sweep.solve(g)
    assert sol.valid and sol.converged
    # Baran-Wu base case: ~202.7 kW loss, v_min ~0.913 pu
    assert 202.0 < sol.P_loss_kw < 203.5, sol.P_loss_kw
    assert 0.912 < sol.v_min < 0.914, sol.v_min
    assert sol.band_fraction < 1.0            # buses below 0.95 exist


def test_sweep_converges_in_few_sweeps(fixture, sweep):
    _, _, g = fixture
    sol = sweep.solve(g)
    assert 1 < sol.sweeps <= 50


def test_sweep_reconfigured_case(fixture, sweep):
    _, _, g = fixture
    s = _reconfigured_status(g)
    ok, _ = topological_checks(g, s)
    assert ok
    sol = sweep.solve(g, s)
    assert sol.valid and sol.converged
    assert sol.P_loss_kw > 0


# ------------------------------------------------------------- ALG 6

def _scenarios(fixture):
    tables, _, g = fixture
    s2 = _reconfigured_status(g)
    return [
        ("base", g, None, {"tables": tables}),
        ("reconfig_1", g, s2, {"tables": tables}),
    ]


def test_parity_gate_passes(fixture, sweep, pp_backend):
    rep = parity_check(sweep, pp_backend, _scenarios(fixture))
    assert rep.gate, rep.failures


def test_parity_metrics_close(fixture, sweep, pp_backend):
    tables, _, g = fixture
    a = sweep.solve(g)
    b = pp_backend.solve(g, tables=tables)
    assert abs(a.P_loss_kw - b.P_loss_kw) < TOLERANCES["P_loss_kw"]
    assert abs(a.v_min - b.v_min) < TOLERANCES["v_min"]
    slack = g.bus_pos(g.meta.slack_bus)
    dv = np.max(np.abs(np.delete(np.abs(a.V), slack)
                       - np.delete(np.abs(b.V), slack)))
    assert dv < 0.005
