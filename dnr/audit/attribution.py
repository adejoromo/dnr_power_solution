"""ALG 19: gradient attribution and per-expert sensitivity fingerprints.

At every routed step the layer backpropagates action-score gradients to
input features and aggregates per expert. Stability of a fingerprint across
scenarios is the operational definition of a robust specialist; instability
flags the loop for review (Concept C21). The output is the interpretability
section of the deployment report and the evidence for reviewer inspection
of the routing behaviour.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch


@dataclass
class ExpertFingerprint:
    """Gradient-based sensitivity of one expert across a scenario set."""
    expert_idx: int
    tie_edge: int
    mean_sensitivity: np.ndarray      # (n_features,) mean |grad| over steps
    variance: float                   # scalar: mean variance across scenarios
    gate_weight_mean: float
    gate_weight_std: float
    n_steps_routed: int
    flagged: bool = False             # low data or extreme gate entropy
    flag_reason: str = ""


@dataclass
class AttributionReport:
    fingerprints: list[ExpertFingerprint]
    gate_entropy_mean: float
    gate_entropy_std: float
    top_features: list[tuple]        # [(feature_name, mean_sensitivity)]
    flags: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "gate_entropy_mean": round(self.gate_entropy_mean, 4),
            "gate_entropy_std": round(self.gate_entropy_std, 4),
            "flags": self.flags,
            "top_features": self.top_features[:5],
            "experts": [
                {"k": fp.expert_idx, "tie": fp.tie_edge,
                 "steps": fp.n_steps_routed,
                 "gate_mean": round(fp.gate_weight_mean, 4),
                 "flagged": fp.flagged}
                for fp in self.fingerprints],
        }


NODE_FEAT_NAMES = ["V_mag", "Pd_norm", "Qd_norm", "is_slack"]
EDGE_FEAT_NAMES = ["r_pu", "x_pu", "switch_status", "is_tie"]


def attribution_fingerprint(policy, env, n_scenarios: int = 5,
                             profile_scales: list | None = None,
                             seed: int = 0) -> AttributionReport:
    """ALG 19: compute gradient sensitivity fingerprints for every expert.

    For each scenario the policy rolls out greedily; at every routed step
    the action score gradient w.r.t. the input node and edge features is
    computed by backprop. Sensitivities are aggregated per routed expert.
    """
    scales = (profile_scales or [1.0] * n_scenarios)[:n_scenarios]
    # accumulation keyed by the routed open branch (its loop identity): the
    # open set changes during an episode, so the key is the branch, not a slot
    expert_grads: dict[int, list[np.ndarray]] = {}
    expert_gate_weights: dict[int, list[float]] = {}
    entropies: list[float] = []

    for scale in scales:
        env.profile_scale = scale
        obs = env.reset()
        for _ in range(env.max_steps):
            cycles = {t: env._cycle_edges(t) for t in env._open_branches()}
            feasible = env.feasible_actions()
            if not feasible:
                break
            policy.set_solution(env.sol)
            cm = getattr(env, "coupling_mask", None)
            if cm is not None:
                policy.set_coupling_mask(cm)

            # attach grad to node and edge features. The tensors are created on
            # the policy's device: a copy made after this point would not carry
            # the gradient back to these leaves (GPU attribution came back empty).
            dev = policy._device
            node = torch.as_tensor(obs.node_feats, dtype=torch.float32,
                                   device=dev).requires_grad_(True)
            edge = torch.as_tensor(obs.edge_feats, dtype=torch.float32,
                                   device=dev).requires_grad_(True)
            eidx = torch.as_tensor(obs.edge_index, dtype=torch.long, device=dev)
            H, Z = policy.encoder(node, edge, eidx)

            from dnr.models.scoring import loop_features
            ties = sorted(cycles.keys())
            if not ties:
                break
            lf = torch.stack([
                loop_features(obs, env.sol, t, cycles[t], H, Z)
                for t in ties])
            routing = policy.gate(lf)
            entropies.append(
                float(-(routing * (routing + 1e-9).log()).sum().detach()))

            # the routed loop is the open branch with the highest gate weight;
            # its candidate exchanges are scored by the shared scorer
            k_pos = int(routing.argmax())
            t_edge = ties[k_pos]
            pairs = [(t_edge, o) for (t, o) in feasible if t == t_edge]
            if not pairs:
                break

            z_tie = Z[t_edge].unsqueeze(0).expand(len(pairs), -1)
            z_cand = torch.stack([Z[o] for (_, o) in pairs])
            f_rep = lf[k_pos].unsqueeze(0).expand(len(pairs), -1)
            scores = policy.scorer(torch.cat([z_tie, z_cand, f_rep], dim=1))
            loss = scores.sum()
            loss.backward()

            # collect |grad| w.r.t. node and edge features
            expert_gate_weights.setdefault(t_edge, [])
            expert_grads.setdefault(t_edge, [])
            if node.grad is not None and edge.grad is not None:
                g_node = node.grad.abs().mean(dim=0).detach().cpu().numpy()
                g_edge = edge.grad.abs().mean(dim=0).detach().cpu().numpy()
                combined = np.concatenate([g_node, g_edge])
                expert_grads[t_edge].append(combined)
            expert_gate_weights[t_edge].append(float(routing[k_pos].detach()))

            # step env
            policy.zero_grad()
            a, _, _ = policy.act(obs, cycles, feasible, greedy=True)
            r = env.step(a)
            obs = r.observation
            if r.done:
                break

    # build fingerprints
    fingerprints = []
    feat_names = NODE_FEAT_NAMES + EDGE_FEAT_NAMES
    for k, t in enumerate(sorted(expert_grads)):
        grads = expert_grads[t]
        gate_w = expert_gate_weights[t]
        if grads:
            arr = np.vstack(grads)
            mean_s = arr.mean(axis=0)
            variance = float(arr.var(axis=0).mean())
        else:
            mean_s = np.zeros(len(feat_names))
            variance = 0.0
        fp = ExpertFingerprint(
            expert_idx=k,
            tie_edge=t,                 # the open branch whose loop was routed
            mean_sensitivity=mean_s,
            variance=variance,
            gate_weight_mean=float(np.mean(gate_w)) if gate_w else 0.0,
            gate_weight_std=float(np.std(gate_w)) if gate_w else 0.0,
            n_steps_routed=len(grads))
        # flag: very few steps routed or very high variance
        if fp.n_steps_routed < 2:
            fp.flagged = True
            fp.flag_reason = "insufficient routing data"
        elif fp.variance > 1.0:
            fp.flagged = True
            fp.flag_reason = "high sensitivity variance"
        fingerprints.append(fp)

    # top features across all experts
    all_sens = np.vstack([fp.mean_sensitivity for fp in fingerprints
                           if fp.mean_sensitivity.sum() > 0]) \
        if any(fp.mean_sensitivity.sum() > 0 for fp in fingerprints) \
        else np.zeros((1, len(feat_names)))
    global_mean = all_sens.mean(axis=0)
    top_features = sorted(zip(feat_names, global_mean.tolist()),
                           key=lambda x: x[1], reverse=True)
    flags = [f.flag_reason for f in fingerprints if f.flagged and f.flag_reason]

    return AttributionReport(
        fingerprints=fingerprints,
        gate_entropy_mean=float(np.mean(entropies)) if entropies else 0.0,
        gate_entropy_std=float(np.std(entropies)) if entropies else 0.0,
        top_features=top_features,
        flags=flags)
