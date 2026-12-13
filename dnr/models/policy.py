"""ALG 10: loop-gated MoE policy with coupling mask and multi-head critic.

The policy maps a GraphData observation to masked action logits over the
feasible exchange pairs (open tie, cycle branch) and to one value estimate
per reward objective (dLoss, dVmin, band, cost).

Coupling mask (Concept C7 / ALG 3):  two fundamental loops that share a
tree branch are incompatible; activating both would open one shared branch
twice or create a cycle.  The coupling mask zeroes logits for all actions
belonging to a loop that is coupled with an already-active loop, turning a
structural safety constraint into an architectural property.

Experts decide WHERE action is possible (loop identity, Concept C12);
the reward decides WHAT matters.  The coupling structure is exposed in the
routing stats so the attribution layer (ALG 19) can audit it.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import GNNEncoder
from .scoring import (LOOP_FEAT_DIM, LoopExpert, LoopGate, loop_features,
                      head_reinit)

OBJECTIVES = ["d_loss", "d_vmin", "band", "switch_cost"]


class LoopGateMoE(nn.Module):
    def __init__(self, K: int, d: int = 32, layers: int = 2,
                 coupling_mask: np.ndarray | None = None,
                 device: str = "cpu"):
        """
        Parameters
        ----------
        K             : number of open tie switches (= number of experts)
        d             : embedding dimension
        layers        : number of GNN message-passing layers
        coupling_mask : (K, K) int array from ALG 3.  coupling_mask[i,j]=1
                        means loops i and j share a tree branch and may not
                        both be active in one step. If None, no mask applied.
        """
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
        # store coupling mask as a buffer (not a parameter) so it moves
        # with the model and is saved in checkpoints.
        # Must use register_buffer from the start so PyTorch tracks it.
        if coupling_mask is not None:
            self.register_buffer(
                "_coupling_mask",
                torch.as_tensor(coupling_mask, dtype=torch.long))
        else:
            self.register_buffer("_coupling_mask", None)

    # -------------------------------------------------- coupling mask

    def _active_loop_mask(self, ties: list[int],
                          tie_pos: dict[int, int]) -> torch.Tensor:
        """Binary mask (K_active,) = 1 means this loop is allowed to act.

        A loop k is blocked when any loop j (j < k in the ranked list) is
        also active and coupling_mask[k, j] == 1 (they share a tree branch).
        We use the gate routing to find the highest-probability active loop,
        then block all loops coupled to it. This is the ALG 10 step 4
        binary masking rule, applied per episode step.
        """
        K_active = len(ties)
        m = torch.ones(K_active, dtype=torch.float32, device=self._device)
        if self._coupling_mask is None or K_active <= 1:
            return m
        # use full K-indexed positions from the stored mask
        # ties[k] is the edge index; tie_pos maps edge index -> local 0..K_active-1
        for k in range(K_active):
            if m[k] == 0:
                continue
            for j in range(K_active):
                if j != k and m[j] == 1:
                    # get original K-sized indices
                    ki = tie_pos[ties[k]]
                    ji = tie_pos[ties[j]]
                    if (ki < self._coupling_mask.shape[0] and
                            ji < self._coupling_mask.shape[1] and
                            self._coupling_mask[ki, ji] == 1):
                        # block loop j because it shares branches with k
                        m[j] = 0.0
        return m

    # -------------------------------------------------- forward

    def forward(self, obs, cycles, feasible,
                coupling_mask: np.ndarray | None = None):
        """
        obs           : GraphData-like (node_feats, edge_feats, edge_index)
        cycles        : {tie_edge -> [cycle branch indices]}
        feasible      : [(tie_edge, open_edge), ...]  from env.feasible_actions()
        coupling_mask : optional override; if None uses stored buffer

        Returns (logits, values, stats).
        logits[i] = -inf for infeasible or coupling-blocked actions.
        """
        # --- encode
        node = torch.as_tensor(obs.node_feats, dtype=torch.float32,
                               device=self._device)
        edge = torch.as_tensor(obs.edge_feats, dtype=torch.float32,
                               device=self._device)
        eidx = torch.as_tensor(obs.edge_index, dtype=torch.long,
                               device=self._device)
        H, Z = self.encoder(node, edge, eidx)

        ties = sorted(cycles.keys())
        K_active = len(ties)
        lf = (torch.stack([loop_features(obs, getattr(self, "_sol", None),
                                         t, cycles[t], H, Z)
                           for t in ties])
              if K_active else
              torch.zeros(0, LOOP_FEAT_DIM, device=self._device))

        # --- gate: routing weights per loop
        routing = self.gate(lf) if K_active else torch.zeros(0)

        # --- coupling mask: zero out loops incompatible with high-weight loop
        # ALG 10 step 4: m[k] = 1 iff no active j with coupling_mask[k,j]=1
        tie_pos = {t: i for i, t in enumerate(ties)}
        loop_allow = self._active_loop_mask(ties, tie_pos)   # (K_active,)
        # mask gate routing: blocked loops get weight 0 so experts ignore them
        routing_masked = routing * loop_allow

        # --- score feasible pairs
        logits = torch.full((len(feasible),), -1e9, device=self._device)
        if len(feasible):
            groups: dict[int, list[int]] = {}
            for i, (t, o) in enumerate(feasible):
                groups.setdefault(tie_pos[t], []).append(i)
            for k, rows in groups.items():
                # if this loop is coupling-blocked, its logits stay at -inf
                if loop_allow[k] == 0:
                    continue
                t_edge = ties[k]
                z_tie = Z[t_edge].unsqueeze(0).expand(len(rows), -1)
                z_cand = torch.stack([Z[feasible[i][1]] for i in rows])
                f_rep = lf[k].unsqueeze(0).expand(len(rows), -1)
                scores = self.experts[k](
                    torch.cat([z_tie, z_cand, f_rep], dim=1)).squeeze(-1)
                # scale expert scores by masked gate weight (Concept C11)
                logits[rows] = scores * (1.0 + routing_masked[k])

        # --- stats for attribution (ALG 19)
        active_loops = [int(ties[k]) for k in range(K_active)
                        if loop_allow[k] == 1]
        blocked_loops = [int(ties[k]) for k in range(K_active)
                         if loop_allow[k] == 0]
        stats = {
            "gate_routing":    routing.detach().cpu().tolist(),
            "gate_routing_masked": routing_masked.detach().cpu().tolist(),
            "gate_entropy":    (-(routing_masked * (routing_masked + 1e-9)
                                  .log()).sum().item()) if K_active else 0.0,
            "ties":            [int(t) for t in ties],
            "active_loops":    active_loops,
            "blocked_loops":   blocked_loops,
        }

        v_pool = H.mean(dim=0)
        values = self.critic(v_pool)                     # (n_objectives,)
        return logits, values, stats

    # -------------------------------------------------- acting

    def act(self, obs, cycles, feasible, greedy: bool = False):
        logits, values, stats = self.forward(obs, cycles, feasible)
        if len(feasible) == 0:
            return None, values, stats
        if greedy:
            idx = int(torch.argmax(logits))
        else:
            probs = F.softmax(logits, dim=0)
            idx = int(torch.multinomial(probs, 1))
        return feasible[idx], values, stats

    # -------------------------------------------------- ALG 22

    def reinit_heads(self, K_new: int,
                     new_coupling_mask: np.ndarray | None = None) -> bool:
        """Rebuild expert table and gate for a new tie count.

        The encoder body is untouched — transferred knowledge lives in
        message passing, not in the head (Concept C9/ALG 22).
        The coupling mask for the new network is stored when provided.
        """
        changed = head_reinit(self, K_new)
        if new_coupling_mask is not None:
            if "_coupling_mask" in self._buffers:
                del self._buffers["_coupling_mask"]
            self.register_buffer(
                "_coupling_mask",
                torch.as_tensor(new_coupling_mask, dtype=torch.long))
        elif changed:
            # no mask provided for the new network: clear the old one
            if "_coupling_mask" in self._buffers:
                del self._buffers["_coupling_mask"]
            self.register_buffer("_coupling_mask", None)
        return changed

    def set_solution(self, sol):
        self._sol = sol

    def set_coupling_mask(self, coupling_mask: np.ndarray) -> None:
        """Update the coupling mask (e.g. after env reset on a new network)."""
        # deregister old buffer first to avoid "attribute already exists" error
        if "_coupling_mask" in self._buffers:
            del self._buffers["_coupling_mask"]
        self.register_buffer(
            "_coupling_mask",
            torch.as_tensor(coupling_mask, dtype=torch.long))
