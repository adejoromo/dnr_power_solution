"""GraphData / NetworkMeta and the size-agnostic graph object (ALG 2).

Feature contract (locked, Concept C8/C9):
- node features: [V_mag, Pd_norm, Qd_norm, is_slack]            (N, 4)
- edge features: [r_pu, x_pu, switch_status, is_tie]            (E, 4)
- edge_index registers both orientations for direction-free message passing
- tie_mask holds the indices of the tie (normally-open) branches, length K
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .contract import V_BAND, NetworkTables

# feature layout contract (asserted, never assumed)
NODE_FEATS = ["V_mag", "Pd_norm", "Qd_norm", "is_slack"]
EDGE_FEATS = ["r_pu", "x_pu", "switch_status", "is_tie"]
FN, FE = len(NODE_FEATS), len(EDGE_FEATS)


@dataclass
class NetworkMeta:
    base_mva: float
    base_kv: float
    slack_bus: int
    v_band: tuple = V_BAND
    schema_version: str = "v1_balanced"
    source: str = ""


@dataclass
class GraphData:
    node_feats: np.ndarray        # (N, FN)
    edge_feats: np.ndarray        # (E, FE)
    edge_index: np.ndarray        # (2, 2E) both directions
    tie_mask: np.ndarray           # (K,) indices of tie edges into the E-list
    meta: NetworkMeta
    bus_ids: np.ndarray            # (N,) original bus ids, positional index map
    branch_ids: np.ndarray         # (E,)
    status: np.ndarray             # (E,) current switch states (1 closed)
    is_tie: np.ndarray             # (E,)

    @property
    def n_buses(self) -> int:
        return self.node_feats.shape[0]

    @property
    def n_edges(self) -> int:
        return self.edge_feats.shape[0]

    @property
    def n_ties(self) -> int:
        return len(self.tie_mask)

    def bus_pos(self, bus_id: int) -> int:
        return int(np.where(self.bus_ids == bus_id)[0][0])


def build_graph_data(tables: NetworkTables, meta: NetworkMeta | None = None) -> GraphData:
    """ALG 2: canonical tables -> GraphData with per-unit edge impedances."""
    bus, br, cfg = tables.bus, tables.branch, tables.config
    if meta is None:
        meta = NetworkMeta(base_mva=cfg["base_mva"], base_kv=cfg["base_kv"],
                           slack_bus=cfg["slack_bus"],
                           schema_version=tables.schema_version, source=tables.source)

    N, E = len(bus), len(br)
    bus_ids = bus["bus_id"].to_numpy(dtype=np.int64)
    pos = {int(b): i for i, b in enumerate(bus_ids)}

    # per-unit conversion: Z_base = V_base^2 / S_base (ohms)
    Z_base = (meta.base_kv * 1000.0) ** 2 / (meta.base_mva * 1e6)

    node_feats = np.zeros((N, FN), dtype=np.float64)
    node_feats[:, 0] = 1.0                                   # flat start V_mag
    node_feats[:, 1] = np.asarray(tables.pd_pu, dtype=np.float64)
    node_feats[:, 2] = np.asarray(tables.qd_pu, dtype=np.float64)
    node_feats[:, 3] = (bus_ids == meta.slack_bus).astype(np.float64)

    edge_feats = np.zeros((E, FE), dtype=np.float64)
    edge_feats[:, 0] = br["r_ohm"].to_numpy(dtype=np.float64) / Z_base
    edge_feats[:, 1] = br["x_ohm"].to_numpy(dtype=np.float64) / Z_base
    edge_feats[:, 2] = br["status"].to_numpy(dtype=np.float64)
    edge_feats[:, 3] = br["is_tie"].to_numpy(dtype=np.float64)

    src = np.array([pos[int(f)] for f in br["from_bus"]], dtype=np.int64)
    dst = np.array([pos[int(t)] for t in br["to_bus"]], dtype=np.int64)
    edge_index = np.vstack([np.concatenate([src, dst]),
                            np.concatenate([dst, src])])          # both directions

    tie_mask = np.where(edge_feats[:, 3] == 1.0)[0].astype(np.int64)

    # contract lock (ALG 2 step 13)
    assert node_feats.shape[1] == FN and edge_feats.shape[1] == FE

    return GraphData(
        node_feats=node_feats, edge_feats=edge_feats, edge_index=edge_index,
        tie_mask=tie_mask, meta=meta, bus_ids=bus_ids,
        branch_ids=br["branch_id"].to_numpy(dtype=np.int64),
        status=edge_feats[:, 2].copy(), is_tie=edge_feats[:, 3].copy(),
    )
