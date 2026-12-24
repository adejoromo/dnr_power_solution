"""Tier-2 beam search tests (ALG 21).

Without a policy the beam expands every feasible exchange (pure solver
lookahead with beam memory), which should approach the oracle result.
With an untrained policy it explores the policy's top-k ranking.
"""
from pathlib import Path
import numpy as np
import pytest

from dnr.env.graph_env import cycle_edges, feasible_pairs, open_branches
from dnr.io.csv_canonical import validate_and_load
from dnr.schema.graph import build_graph_data
from dnr.solvers.base import topological_checks
from dnr.solvers.bfs_balanced import BFSSweepSolver

DATA = Path(__file__).parent.parent / "data" / "ieee33"


@pytest.fixture(scope="module")
def setup():
    tables, meta = validate_and_load(DATA)
    g = build_graph_data(tables, meta)
    base = BFSSweepSolver().solve(g)
    return g, base


# ------------------------------------------------------- module helpers

def test_cycle_edges_module(setup):
    g, _ = setup
    tie = next(t for t in g.tie_mask if
               {int(g.bus_ids[int(g.edge_index[0, t])]),
                int(g.bus_ids[int(g.edge_index[1, t])])} == {9, 15})
    edges = cycle_edges(g, g.status, int(tie))
    assert len(edges) == 6


def test_feasible_pairs_count(setup):
    g, _ = setup
    pairs = feasible_pairs(g, g.status)
    assert len(pairs) == 59
    assert len(open_branches(g, g.status)) == 5


def test_feasible_pairs_empty_when_all_closed(setup):
    g, _ = setup
    st = g.status.copy()
    for t in g.tie_mask:
        st[t] = 1
    # closing all ties without opening branches -> not radial, but pairs
    # only come from OPEN ties, so none remain
    assert feasible_pairs(g, st) == []


# ------------------------------------------------------- beam search

def test_beam_search_without_policy_finds_good_config(setup):
    from dnr.service.jobs import beam_search
    g, base = setup
    res = beam_search(g, BFSSweepSolver(), None, base,
                      beam_width=4, topk=10, max_depth=6)
    assert res["sol"].converged
    assert res["sol"].P_loss_kw < 160.0, res["sol"].P_loss_kw
    assert res["configs_evaluated"] > 10
    # every action in the chain is a valid (tie, open) exchange
    for rec in res["actions"]:
        assert rec.tie_edge != rec.open_edge


def test_beam_result_is_radial(setup):
    from dnr.service.jobs import beam_search
    g, base = setup
    res = beam_search(g, BFSSweepSolver(), None, base,
                      beam_width=3, topk=8, max_depth=5)
    st = g.status.copy()
    for rec in res["actions"]:
        st[rec.tie_edge] = 1
        st[rec.open_edge] = 0
    ok, why = topological_checks(g, st)
    assert ok, why


def test_beam_search_with_untrained_policy(setup):
    from dnr.service.jobs import beam_search
    from dnr.models.policy import LoopGateMoE
    g, base = setup
    pol = LoopGateMoE(K=g.n_ties, d=16)
    pol.set_solution(base)
    res = beam_search(g, BFSSweepSolver(), pol, base,
                      beam_width=4, topk=5, max_depth=4)
    # must always return a converged, valid solution (may not improve)
    assert res["sol"].converged
    assert res["sol"].P_loss_kw > 0


def test_beam_never_worse_than_baseline(setup):
    from dnr.service.jobs import beam_search
    g, base = setup
    res = beam_search(g, BFSSweepSolver(), None, base,
                      beam_width=2, topk=6, max_depth=6)
    # the beam keeps the best verified config: never above baseline
    assert res["sol"].P_loss_kw <= base.P_loss_kw + 1e-6
