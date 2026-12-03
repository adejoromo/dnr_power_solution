"""ALG 10: loop-gated MoE policy with per-edge tie scorer and multi-head critic.

The policy maps a GraphData observation to masked action logits over the
feasible exchange pairs (open tie, cycle branch) and to one value estimate
per reward objective (dLoss, dVmin, band, cost). Experts decide WHERE action
is possible (loop identity); the reward decides WHAT matters (Concept C12).
The coupling structure between loops is exposed in the routing stats so the
attribution layer (ALG 19) can audit it.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import GNNEncoder
from .scoring import (LOOP_FEAT_DIM, LoopExpert, LoopGate, loop_features,
                      head_reinit)


OBJECTIVES = ["d_loss", "d_vmin", "band", "switch_cost"]


class LoopGateMoE(nn.Module):
    def __init__(self, K: int, d: int = 32, layers: int = 2,
                 fn: int = 4, fe: int = 4, device: str = "cpu"):
        super().__init__()
        self.encoder = GNNEncoder(d=d, layers=layers)
        self.K = K
        self._device = device
        self.experts = nn.ModuleList([LoopExpert(d) for _ in range(K)])
        self.gate = LoopGate()
        self.critic = nn.Sequential(
            nn.Linear(d, d), nn.ReLU(), nn.Linear(d, len(OBJECTIVES)))
        self.reinit_log: list[str] = []
        self.d = d

    # ---------------------------------------------------------- forward

    def forward(self, obs, cycles, feasible):
        """obs: GraphData-like (tensors on self._device);
        cycles: {tie_edge -> cycle branch indices} for the open ties;
        feasible: list of (tie_edge, open_edge) pairs (env.feasible_actions()).

        Returns logits over `feasible` (masked to -inf where impossible),
        the multi-objective value estimate and routing stats. All feasible
        pairs of one loop are scored in a single batched expert call.
        """
        node = torch.as_tensor(obs.node_feats, dtype=torch.float32,
                               device=self._device)
        edge = torch.as_tensor(obs.edge_feats, dtype=torch.float32,
                               device=self._device)
        eidx = torch.as_tensor(obs.edge_index, dtype=torch.long,
                               device=self._device)
        H, Z = self.encoder(node, edge, eidx)

        ties = sorted(cycles.keys())
        lf = torch.stack([
            loop_features(obs, getattr(self, "_sol", None), t, cycles[t], H, Z)
            for t in ties]) if ties else torch.zeros(0, LOOP_FEAT_DIM,
                                                     device=self._device)
        routing = self.gate(lf) if len(ties) else torch.zeros(0)

        logits = torch.full((len(feasible),), -1e9, device=self._device)
        if len(feasible):
            # group feasible pairs by their loop (tie) and batch each group
            tie_pos = {t: i for i, t in enumerate(ties)}
            groups: dict[int, list[int]] = {}
            for i, (t, o) in enumerate(feasible):
                groups.setdefault(tie_pos[t], []).append(i)
            for k, rows in groups.items():
                t = ties[k]
                z_tie = Z[t].unsqueeze(0).expand(len(rows), -1)
                z_cand = torch.stack([Z[feasible[i][1]] for i in rows])
                f_rep = lf[k].unsqueeze(0).expand(len(rows), -1)
                scores = self.experts[k](
                    torch.cat([z_tie, z_cand, f_rep], dim=1)).squeeze(-1)
                logits[rows] = scores * (1.0 + routing[k])
        # gate entropy and expert usage feed the attribution layer (ALG 19)
        stats = {
            "gate_routing": routing.detach().cpu().tolist(),
            "gate_entropy": (-(routing * (routing + 1e-9).log()).sum()
                             .item()) if len(ties) else 0.0,
            "ties": [int(t) for t in ties],
        }

        v_pool = H.mean(dim=0)
        values = self.critic(v_pool)                     # (n_objectives,)
        return logits, values, stats

    # ---------------------------------------------------------- acting

    def act(self, obs, cycles, feasible, greedy: bool = False):
        logits, values, stats = self.forward(obs, cycles, feasible)
        if len(feasible) == 0:
            return None, values, stats
        if greedy:
            idx = int(torch.argmax(logits))
        else:
            idx = int(torch.multinomial(F.softmax(logits, dim=0), 1))
        return feasible[idx], values, stats

    # ---------------------------------------------------------- ALG 22

    def reinit_heads(self, K_new: int) -> bool:
        return head_reinit(self, K_new)

    # convenience for the env bridge
    def set_solution(self, sol):
        self._sol = sol
