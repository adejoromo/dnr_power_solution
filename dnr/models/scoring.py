"""Loop features, gate MLP, per-edge tie scorer and head re-initialization.

Concepts C11/C12: experts correspond to fundamental loops (one per open
tie), the gate routes by loop identity so every expert has a physical
meaning, and the expert count is discovered from the data (K = number of
open ties), never configured by hand. Goals stay out of the experts and
live in the reward and the multi-objective critic heads.

ALG 22: the expert table and gate are sized by K; when a checkpoint meets
a network with a different tie count only these heads are re-initialized,
the encoder body transfers untouched.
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
    vmag = np.abs(sol.V) if sol is not None and sol.V is not None \
        else np.ones(g.n_buses)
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
    """ALG 22: rebuild the action head and gate when the tie count differs.

    The encoder body is untouched - transferred knowledge lives in the
    message passing, not in the head. Returns True if a re-init happened.
    """
    if policy.K == K_new:
        policy.reinit_log.append("reused")
        return False
    d = policy.encoder.d
    policy.experts = nn.ModuleList(
        [LoopExpert(d) for _ in range(K_new)]).to(policy._device)
    policy.gate = LoopGate().to(policy._device)
    policy.K = K_new
    policy.reinit_log.append(f"reinit(K={K_new})")
    return True
