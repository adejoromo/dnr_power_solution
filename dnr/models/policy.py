"""ALG 10: loop-gated MoE policy with multi-head critic.

The policy maps a GraphData observation to action logits over feasible
exchange pairs (close open branch, open cycle branch) and to one value
estimate per reward objective (dLoss, dVmin, band, cost).

The gate routes over the open branches by loop identity (Concept C11); one
shared scorer rates each exchange from its branch embeddings and the routed
loop's features. The reward decides WHAT matters. Each categorical action
selects one loop exchange, so loop coupling does not make an individual
exchange infeasible.
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import FlatEncoder, GNNEncoder
from .scoring import (LOOP_FEAT_DIM, LoopExpert, LoopGate, loop_features,
                      head_reinit)

OBJECTIVES = ["d_loss", "d_vmin", "band", "switch_cost"]


def resolve_device(value: str | None = None) -> str:
    """Device for policy inference: DNR_DEVICE = cpu | cuda (default cpu).

    Fails loudly on an unknown value or on cuda without a usable CUDA build,
    instead of silently running on the CPU.
    """
    dev = (value or os.environ.get("DNR_DEVICE") or "cpu").strip().lower()
    if dev not in ("cpu", "cuda"):
        raise ValueError(f"DNR_DEVICE must be 'cpu' or 'cuda', got {dev!r}")
    if dev == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("DNR_DEVICE=cuda but PyTorch cannot see a CUDA device")
    return dev


class LoopGateMoE(nn.Module):
    def __init__(self, K: int, d: int = 32, layers: int = 2,
                 coupling_mask: np.ndarray | None = None,
                 device: str = "cpu", encoder: str = "gnn",
                 gated: bool = True):
        """
        Parameters
        ----------
        K             : number of open branches (loop-closing candidates);
                        metadata only, the parameters do not depend on it
        d             : embedding dimension
        layers        : number of GNN message-passing layers
        coupling_mask : (K, K) int array from ALG 3. Describes shared tree
                        branches; it does not invalidate a single exchange.
        """
        super().__init__()
        if encoder == "gnn":
            self.encoder = GNNEncoder(d=d, layers=layers)
        elif encoder == "flat":                 # ablation A1: no message passing
            self.encoder = FlatEncoder(d=d)
        else:
            raise ValueError(f"unknown encoder {encoder!r}; use 'gnn' or 'flat'")
        # gated=True: loop-gated MoE (A3). gated=False: dense head that scores
        # every exchange from its branch embeddings alone (A1, A2 arms).
        self.encoder_kind = encoder
        self.gated = gated
        self.K = K
        self._device = device
        # one shared action scorer for every candidate exchange; the gate
        # below routes over the open branches by their loop features. Neither
        # depends on K, so the network size does not change the parameters.
        self.scorer = LoopExpert(d) if gated else LoopExpert(d, loop_dim=0)
        self.gate = LoopGate() if gated else None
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
        # parameters must live where the inputs are computed, or the first
        # forward pass fails with a device mismatch
        self.to(device)

    # -------------------------------------------------- forward

    def forward(self, obs, cycles, feasible,
                coupling_mask: np.ndarray | None = None):
        """
        obs           : GraphData-like (node_feats, edge_feats, edge_index)
        cycles        : {tie_edge -> [cycle branch indices]}
        feasible      : [(tie_edge, open_edge), ...]  from env.feasible_actions()
        coupling_mask : accepted for API compatibility; individual exchanges
                        are not masked by pairwise loop coupling

        Returns (logits, values, stats).
        logits[i] scores the corresponding feasible exchange.
        """
        # --- encode
        node = torch.as_tensor(obs.node_feats, dtype=torch.float32,
                               device=self._device)
        edge = torch.as_tensor(obs.edge_feats, dtype=torch.float32,
                               device=self._device)
        eidx = torch.as_tensor(obs.edge_index, dtype=torch.long,
                               device=self._device)
        H, Z = self.encoder(node, edge, eidx)
        if not self.gated:
            return self._forward_dense(H, Z, feasible, cycles)

        ties = sorted(cycles.keys())                      # open branches (K)
        K_active = len(ties)
        lf = (torch.stack([loop_features(obs, getattr(self, "_sol", None),
                                         t, cycles[t], H, Z)
                           for t in ties])
              if K_active else
              torch.zeros(0, LOOP_FEAT_DIM, device=self._device))

        # --- gate: routing weight of each open branch's loop (Concept C11)
        routing = self.gate(lf) if K_active else torch.zeros(0, device=self._device)
        pos = {t: i for i, t in enumerate(ties)}

        # --- score every feasible exchange (close t, open o) with the shared
        # scorer; the candidate sees both branch embeddings and the loop
        # features of the branch being closed, weighted by its routing
        logits = torch.full((len(feasible),), -1e9, device=self._device)
        if len(feasible):
            t_idx = torch.as_tensor([t for t, _ in feasible], dtype=torch.long,
                                    device=self._device)
            o_idx = torch.as_tensor([o for _, o in feasible], dtype=torch.long,
                                    device=self._device)
            p_idx = torch.as_tensor([pos[t] for t, _ in feasible],
                                    dtype=torch.long, device=self._device)
            feats = torch.cat([Z[t_idx], Z[o_idx], lf[p_idx]], dim=1)
            scores = self.scorer(feats).squeeze(-1)
            logits = scores * (1.0 + routing[p_idx])

        # --- stats for attribution (ALG 19)
        stats = {
            "gate_routing":    routing.detach().cpu().tolist(),     # per open branch
            "gate_entropy":    (-(routing * (routing + 1e-9)
                                  .log()).sum().item()) if K_active else 0.0,
            "ties":            [int(t) for t in ties],               # open branches
            "active_loops":    [int(t) for t in ties],
            "blocked_loops":   [],
        }

        v_pool = H.mean(dim=0)
        values = self.critic(v_pool)                     # (n_objectives,)
        return logits, values, stats

    def _forward_dense(self, H, Z, feasible, cycles):
        """Dense head: score each exchange from (Z[close], Z[open]); no gate."""
        logits = torch.full((len(feasible),), -1e9, device=self._device)
        if len(feasible):
            t_idx = torch.as_tensor([t for t, _ in feasible], dtype=torch.long,
                                    device=self._device)
            o_idx = torch.as_tensor([o for _, o in feasible], dtype=torch.long,
                                    device=self._device)
            logits = self.scorer(torch.cat([Z[t_idx], Z[o_idx]], dim=1)).squeeze(-1)
        values = self.critic(H.mean(dim=0))
        ties = sorted(int(t) for t in cycles.keys())
        stats = {"gate_routing": [], "gate_entropy": 0.0, "ties": ties,
                 "active_loops": ties, "blocked_loops": []}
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

    def load_policy_state(self, state_dict: dict) -> None:
        """Load a saved state dict, restoring the coupling-mask buffer first.

        A trained policy has the `_coupling_mask` buffer in its state dict, but
        a freshly built one does not, so a plain load_state_dict fails on it.
        """
        mask = state_dict.get("_coupling_mask")
        if mask is not None:
            self.set_coupling_mask(mask.detach().cpu().numpy())
        self.load_state_dict(
            {k: v for k, v in state_dict.items() if k != "_coupling_mask"},
            strict=False)
        # keys left out on purpose: only the mask buffer is allowed to differ
        missing = [k for k in self.state_dict() if k not in state_dict
                   and k != "_coupling_mask"]
        if missing:
            raise RuntimeError(f"checkpoint is missing parameters: {missing[:5]}")

    def set_coupling_mask(self, coupling_mask: np.ndarray) -> None:
        """Update the coupling mask (e.g. after env reset on a new network)."""
        # deregister old buffer first to avoid "attribute already exists" error
        if "_coupling_mask" in self._buffers:
            del self._buffers["_coupling_mask"]
        self.register_buffer(
            "_coupling_mask",
            torch.as_tensor(coupling_mask, dtype=torch.long))
