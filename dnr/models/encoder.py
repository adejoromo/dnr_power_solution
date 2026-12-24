"""ALG 9: size-agnostic GNN encoder with union-sized, schema-masked inputs.

L message-passing layers with shared weights: the parameter count is
independent of network size, so one checkpoint serves a 33-bus and a
119-bus feeder (Concept C8). Input projections are sized for the union of
schema layouts (v1 balanced: fn=4/fe=4; v2 phase-aware adds columns) and a
learned-free schema mask zeroes the inactive columns, so the same weights
serve both schema versions (Concept C9). Edge embeddings are refreshed
from their endpoint nodes each layer; edge_index already carries both
orientations, making message passing direction-free.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# union of schema layouts: v1 (4/4) + v2 phase columns
FN_MAX, FE_MAX = 6, 7


class GNNEncoder(nn.Module):
    def __init__(self, d: int = 32, layers: int = 2,
                 fn_max: int = FN_MAX, fe_max: int = FE_MAX):
        super().__init__()
        self.d, self.layers = d, layers
        self.fn_max, self.fe_max = fn_max, fe_max
        self.in_node = nn.Linear(fn_max, d)
        self.in_edge = nn.Linear(fe_max, d)
        self.msg_node = nn.Linear(2 * d, d)
        self.msg_edge = nn.Linear(d, d)
        self.upd_node = nn.Linear(d, d)
        self.agg_node = nn.Linear(d, d)
        self.upd_edge = nn.Linear(d, d)
        self.link_edge = nn.Linear(2 * d, d)

    @staticmethod
    def schema_mask(fn: int, fe: int, device) -> tuple:
        """Zeroes union-input columns inactive for the current schema (C9)."""
        mn = torch.zeros(FN_MAX, device=device); mn[:fn] = 1.0
        me = torch.zeros(FE_MAX, device=device); me[:fe] = 1.0
        return mn, me

    def forward(self, node_feats, edge_feats, edge_index):
        """node_feats (N, fn), edge_feats (E, fe), edge_index (2, 2E).

        Returns H (N, d), Z (E, d) - the E-list embeddings (one per branch).
        """
        N, fn = node_feats.shape
        E, fe = edge_feats.shape
        assert edge_index.shape[1] == 2 * E, "edge_index must hold both directions"
        device = node_feats.device

        # union-sized inputs with schema masking
        xpad = torch.zeros(N, self.fn_max, device=device)
        xpad[:, :fn] = node_feats
        mn, _ = self.schema_mask(fn, fe, device)
        h = F.relu(self.in_node(xpad * mn))

        zpad = torch.zeros(E, self.fe_max, device=device)
        zpad[:, :fe] = edge_feats
        z = F.relu(self.in_edge(zpad))

        src, dst = edge_index[0], edge_index[1]
        for _ in range(self.layers):
            # per-directed-edge message: node pair + edge state
            z_dir = torch.cat([z, z], dim=0)                      # (2E, d)
            pair = torch.cat([h[src], h[dst]], dim=1)            # (2E, 2d)
            msg = F.relu(self.msg_node(pair) + self.msg_edge(z_dir))
            agg = torch.zeros_like(h).index_add(0, dst, msg)     # sum messages
            h = F.relu(self.upd_node(h) + self.agg_node(agg))
            # refresh edge state from its endpoints (first E entries of the
            # directed list are the forward references, one per branch)
            ends = torch.cat([h[src[:E]], h[dst[:E]]], dim=1)     # (E, 2d)
            z = F.relu(self.upd_edge(z) + self.link_edge(ends))
        return h, z


class FlatEncoder(nn.Module):
    """Ablation arm A1: the same inputs and outputs as GNNEncoder, no message passing.

    Node and edge embeddings come from their own features only, so the model
    cannot propagate information along the feeder. Same schema masking and the
    same (H, Z) interface, so the policy head works unchanged.
    """

    def __init__(self, d: int = 32, layers: int = 0,
                 fn_max: int = FN_MAX, fe_max: int = FE_MAX):
        super().__init__()
        self.d, self.layers = d, 0               # no propagation layers
        self.fn_max, self.fe_max = fn_max, fe_max
        self.in_node = nn.Linear(fn_max, d)
        self.in_edge = nn.Linear(fe_max, d)

    def forward(self, node_feats, edge_feats, edge_index):
        N, fn = node_feats.shape
        E, fe = edge_feats.shape
        assert edge_index.shape[1] == 2 * E, "edge_index must hold both directions"
        device = node_feats.device
        xpad = torch.zeros(N, self.fn_max, device=device)
        xpad[:, :fn] = node_feats
        mn, _ = GNNEncoder.schema_mask(fn, fe, device)
        h = F.relu(self.in_node(xpad * mn))
        zpad = torch.zeros(E, self.fe_max, device=device)
        zpad[:, :fe] = edge_feats
        z = F.relu(self.in_edge(zpad))
        return h, z
