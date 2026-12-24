"""ALG 1-3 tests on the IEEE 33-bus fixture (Baran-Wu benchmark).

Expected structural facts:
  - 33 buses, 37 branches, 32 closed, 5 open ties, 1 slack
  - K = 5 fundamental loops
  - loop count equals tie count (Concept C5)
"""
from pathlib import Path

import numpy as np
import pytest

from dnr.io.csv_canonical import validate_and_load
from dnr.schema.contract import NetworkTables
from dnr.schema.graph import build_graph_data, FN, FE
from dnr.schema.loops import find_fundamental_loops

DATA = Path(__file__).parent.parent / "data" / "ieee33"


@pytest.fixture(scope="module")
def loaded():
    return validate_and_load(DATA)


@pytest.fixture(scope="module")
def graph(loaded):
    tables, meta = loaded
    return build_graph_data(tables, meta)


# ---------------------------------------------------------------- ALG 1

def test_validate_and_load_succeeds(loaded):
    tables, meta = loaded
    assert isinstance(tables, NetworkTables)
    assert meta.base_kv == pytest.approx(12.66)
    assert meta.slack_bus == 1
    assert meta.v_band == (0.95, 1.05)


def test_bus_table(loaded):
    tables, _ = loaded
    assert len(tables.bus) == 33
    assert (tables.bus["type"] == "slack").sum() == 1
    # Baran-Wu total load ~3715 kW / 2300 kvar
    assert tables.bus["pd_kw"].sum() == pytest.approx(3715.0, abs=1.0)
    assert tables.bus["qd_kvar"].sum() == pytest.approx(2300.0, abs=1.0)


def test_branch_table(loaded):
    tables, _ = loaded
    br = tables.branch
    assert len(br) == 37
    assert (br["status"] == 1).sum() == 32
    assert (br["is_tie"] == 1).sum() == 5
    assert (br["r_ohm"] > 0).all() and (br["x_ohm"] > 0).all()


def test_per_unit_conversion(loaded):
    tables, _ = loaded
    # base 10 MVA: total ~3.715 MW -> 0.3715 pu
    assert tables.pd_pu.sum() == pytest.approx(3715.0 / (1000 * 10), rel=1e-3)


def test_alias_mapping(tmp_path):
    """Non-canonical headers with alias names load and scale correctly."""
    import pandas as pd
    d = tmp_path
    pd.DataFrame({"Bus": [1, 2, 3], "Pd_MW": [0.1, 0.2, 0.05], "Qd (kvar)": [5, 10, 2]}
                  ).to_csv(d / "bus.csv", index=False)
    pd.DataFrame({"From": [1, 2, 1], "To": [2, 3, 3], "R": [0.5, 0.5, 2.0],
                  "X": [0.5, 0.5, 2.0], "SW": ["closed", "closed", "open"],
                  "Tie": ["no", "no", "yes"]}
                 ).to_csv(d / "branch.csv", index=False)
    pd.DataFrame({"Sbase": [10], "Vbase": [12.66], "slack": [1]}
                 ).to_csv(d / "config.csv", index=False)
    tables, meta = validate_and_load(d)
    assert tables.bus["pd_kw"].tolist() == [100.0, 200.0, 50.0]   # MW -> kW scaled
    assert tables.branch["status"].tolist() == [1, 1, 0]
    assert tables.branch["is_tie"].tolist() == [0, 0, 1]


def test_excel_workbook_loads_canonical_sheets(tmp_path):
    import pandas as pd

    workbook = tmp_path / "network.xlsx"
    with pd.ExcelWriter(workbook) as writer:
        for table in ("bus", "branch", "config"):
            pd.read_csv(DATA / f"{table}.csv").to_excel(
                writer, sheet_name=table, index=False)

    tables, meta = validate_and_load(workbook)
    assert len(tables.bus) == 33
    assert len(tables.branch) == 37
    assert meta.slack_bus == 1


def test_missing_column_rejected_with_alias_hint(tmp_path):
    import pandas as pd
    d = tmp_path
    pd.DataFrame({"bus_id": [1, 2], "pd_kw": [1, 1]}
                 ).to_csv(d / "bus.csv", index=False)      # no qd
    pd.DataFrame({"from_bus": [1], "to_bus": [2], "r_ohm": [1], "x_ohm": [1],
                  "status": [1], "is_tie": [0]}
                 ).to_csv(d / "branch.csv", index=False)
    pd.DataFrame({"base_mva": [10], "base_kv": [12.66], "slack_bus": [1]}
                 ).to_csv(d / "config.csv", index=False)
    with pytest.raises(Exception) as e:
        validate_and_load(d)
    assert "qd_kvar" in str(e.value) and "nearest" in str(e.value)


# ---------------------------------------------------------------- ALG 2

def test_graph_data_shapes(graph):
    assert graph.n_buses == 33
    assert graph.n_edges == 37
    assert graph.n_ties == 5
    assert graph.node_feats.shape == (33, FN)
    assert graph.edge_feats.shape == (37, FE)
    assert graph.edge_index.shape == (2, 74)          # both directions
    assert len(np.unique(graph.edge_index[0])) >= 1


def test_graph_feature_contract(graph):
    # slack one-hot exactly one 1
    assert graph.node_feats[:, 3].sum() == 1
    # V_mag flat start
    assert (graph.node_feats[:, 0] == 1.0).all()
    # per-unit impedances via Z_base = (12.66e3)^2 / 10e6 = 16.03756
    Z_base = (12.66 * 1000) ** 2 / (10 * 1e6)
    r_pu = graph.edge_feats[:, 0]
    assert (r_pu > 0).all()
    # first closed branch of Baran-Wu: 0.0922 ohm, 0.0470 ohm
    assert r_pu[0] == pytest.approx(0.0922 / Z_base, rel=1e-3)
    assert graph.edge_feats[0, 1] == pytest.approx(0.0470 / Z_base, rel=1e-3)
    assert graph.edge_feats[0, 2] == 1 and graph.edge_feats[0, 3] == 0
    # ties: status 0, is_tie 1
    for t in graph.tie_mask:
        assert graph.edge_feats[t, 2] == 0
        assert graph.edge_feats[t, 3] == 1


# ---------------------------------------------------------------- ALG 3

def test_fundamental_loops(graph):
    ls = find_fundamental_loops(graph)
    assert ls.K == 5                      # one loop per tie (Concept C5)
    for lp in ls.loops:
        # each loop contains its tie plus a non-empty tree path
        assert lp.tie_edge in graph.tie_mask
        assert len(lp.tree_edges) >= 1
        assert len(lp.bus_path) >= 2
        # bus path endpoints are the tie endpoints
        u, v = int(graph.edge_index[0, lp.tie_edge]), int(graph.edge_index[1, lp.tie_edge])
        assert lp.bus_path[0] in (u, v)
        assert lp.bus_path[-1] in (u, v)


def test_tree_edges_span(graph):
    ls = find_fundamental_loops(graph)
    assert len(ls.tree_edges) == 32       # N - 1 spanning tree branches


def test_coupling_mask(graph):
    ls = find_fundamental_loops(graph)
    m = ls.coupling_mask
    assert m.shape == (5, 5)
    assert (np.diag(m) == 1).all()        # self-coupling by definition
    for i in range(5):
        for j in range(5):
            if i != j:
                shared = set(ls.loops[i].tree_edges) & set(ls.loops[j].tree_edges)
                assert bool(m[i, j]) == bool(shared)   # mask mirrors shared branches
    # symmetric
    assert (m == m.T).all()
