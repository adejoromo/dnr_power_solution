"""Loop features, gate MLP, per-edge tie scorer and head re-initialization.

Concepts C11/C12 (revised): the gate routes over the open branches by their
loop features (K = number of open branches, found from the data), and one
shared scorer rates every candidate exchange. Routing keeps loop identity
as an input; the scorer no longer has one head per loop. Goals stay out of
the scorer and live in the reward and the multi-objective critic heads.

ALG 22: neither the scorer nor the gate depends on K, so a checkpoint
transfers to a network of another size without rebuilding parameters.
"""
from __future__ import annotations

import torch
import torch.nn as nn

LOOP_FEAT_DIM = 8


def loop_features(g, sol, tie: int, cycle_edges: list[int],
                  H: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
    """Physical + learned features of one loop (fundamental-loop identity).

    [path length, mean |V| on path, min |V| on path, tie r_pu, tie x_pu,
     load on path (pu), mean node embedding norm, mean edge embedding norm]
    """
    import numpy as np
    dev = H.device
    if not cycle_edges:
        return torch.zeros(LOOP_FEAT_DIM, device=dev)
    src = cycle_edges
    buses = []
    for e in src:
        buses.append(int(g.edge_index[0, e]))
    buses.append(int(g.edge_index[1, src[-1]]))
    vmag = (np.abs(sol.V) if sol is not None and sol.V is not None
            else np.asarray(g.node_feats[:, 0]))
    t = int(tie)
    r_tie = float(g.edge_feats[t, 0])
    x_tie = float(g.edge_feats[t, 1])
    path_load = float(sum(g.node_feats[b, 1] for b in buses))
    h_norm = float(H[buses].detach().norm(dim=0).mean()) if len(buses) else 0.0
    z_norm = float(Z[src].detach().norm(dim=0).mean()) if len(src) else 0.0
    vals = torch.tensor([
        len(cycle_edges) / 20.0,
        float(np.mean([vmag[b] for b in buses])),
        float(np.min([vmag[b] for b in buses])),
        r_tie, x_tie, path_load, h_norm, z_norm,
    ], dtype=torch.float32, device=dev)
    return vals


class LoopExpert(nn.Module):
    """One expert: scores exchanges on its own loop (C12: WHERE, not WHAT)."""

    def __init__(self, d: int, loop_dim: int = LOOP_FEAT_DIM):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * d + loop_dim, d),
            nn.ReLU(),
            nn.Linear(d, 1),
        )

    def forward(self, *feats):
        """feats: z_tie, z_cand, f_loop - each (..., d_i); any batch shape."""
        return self.mlp(torch.cat(feats, dim=-1))


class LoopGate(nn.Module):
    """Routes BY LOOP identity: softmax over the open loops (Concept C11)."""

    def __init__(self, loop_dim: int = LOOP_FEAT_DIM, d: int = 32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(loop_dim, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, loop_feats: torch.Tensor) -> torch.Tensor:
        # loop_feats (K, loop_dim) -> routing (K,)
        return torch.softmax(self.mlp(loop_feats).squeeze(-1), dim=0)


def head_reinit(policy, K_new: int) -> bool:
    """ALG 22: record a change of network size.

    The scorer and gate take no K-dependent shape, so a different count of
    open branches needs no parameter rebuild; the encoder and the scorer
    transfer as they are. Returns True when the count changed.
    """
    if policy.K == K_new:
        policy.reinit_log.append("reused")
        return False
    policy.K = K_new
    policy.reinit_log.append(f"resized(K={K_new})")
    return True
