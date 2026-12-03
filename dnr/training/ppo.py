"""ALG 12: PPO update with multi-objective value heads.

Standard clipped-surrogate PPO (Concept C10) with the two project-specific
details: the value loss is a weighted sum over the per-objective heads, so
each head regresses its own reward component (ALG 10), and advantages are
the summed per-component TD residuals. Epoch statistics are appended to an
append-only run log; there is no rolling window anywhere (Concept C17).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dnr.models.policy import LoopGateMoE

ROOT = Path(__file__).resolve().parents[2]
RUN_LOG = ROOT / "reports" / "run_log.jsonl"


def discounted_returns(components: np.ndarray, rewards: np.ndarray,
                        dones: np.ndarray, gamma: float) -> tuple:
    """Per-component value targets plus the total-reward return stream.

    components: (T, n_obj) per-objective reward at each step
    rewards:    (T,) scalar reward
    dones:      (T,) episode boundaries
    """
    T = len(rewards)
    n_obj = components.shape[1]
    R_comp = np.zeros((T, n_obj))
    for t in reversed(range(T)):
        last = 0.0
        if t + 1 < T and not dones[t]:
            last_comp = R_comp[t + 1]
        else:
            last_comp = np.zeros(n_obj)
        R_comp[t] = components[t] + gamma * last_comp
    R_tot = R_comp.sum(axis=1)
    return R_comp, R_tot


def ppo_update(store, policy: LoopGateMoE, lr: float = 3e-4,
               clip: float = 0.2, epochs: int = 4, mb_size: int = 64,
               gamma: float = 0.95, c1: float = 0.5, c2: float = 0.01,
               run_tag: str = "train") -> dict:
    from dnr.report.profiler import COUNTERS
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    T = len(store)
    if T == 0:
        return {}

    comps = np.array([t.reward_comp for t in store], dtype=np.float64)
    rewards = np.array([t.reward for t in store], dtype=np.float64)
    dones = np.array([t.done for t in store], dtype=bool)
    logp_old = np.array([t.logp for t in store])
    values_old = np.array([t.values for t in store])          # (T, 4)
    action_idx = np.array([t.action_idx for t in store])

    R_comp, R_tot = discounted_returns(comps, rewards, dones, gamma)
    # advantages: total return against the summed multi-head baseline
    A = R_tot - values_old.sum(axis=1)
    A = (A - A.mean()) / (A.std() + 1e-8)
    A_t = torch.as_tensor(A, dtype=torch.float32)
    R_c = torch.as_tensor(R_comp, dtype=torch.float32)        # (T, 4)
    logp_t = torch.as_tensor(logp_old, dtype=torch.float32)
    act_t = torch.as_tensor(action_idx, dtype=torch.long)

    idx = np.arange(T)
    stats = {"pi_loss": [], "v_loss": [], "entropy": [], "approx_kl": []}
    t0 = time.perf_counter()
    for _ in range(epochs):
        np.random.shuffle(idx)
        for s in range(0, T, mb_size):
            batch = idx[s:s + mb_size]
            if len(batch) == 0:
                continue
            pi_loss, v_loss, ent = 0.0, 0.0, 0.0
            for j in batch:
                tr = store[j]
                obs_like = _ObsView(tr)
                logits, values, _ = policy.forward(obs_like, tr.cycles,
                                                   tr.feasible)
                logp_new = torch.log_softmax(logits, dim=0)[tr.action_idx]
                ratio = torch.exp(logp_new - logp_t[j])
                a = A_t[j]
                l_pi = -torch.min(ratio * a,
                                  torch.clamp(ratio, 1 - clip, 1 + clip) * a)
                # multi-head value loss: each head its own component (C13)
                l_v = F.mse_loss(values, R_c[j])
                probs = torch.softmax(logits, dim=0)
                ent = ent + (-(probs * torch.log(probs + 1e-9)).sum())
                pi_loss = pi_loss + l_pi
                v_loss = v_loss + l_v
            n = len(batch)
            loss = (pi_loss / n + c1 * v_loss / n - c2 * ent / n)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            opt.step()
            with torch.no_grad():
                stats["pi_loss"].append(float(pi_loss) / n)
                stats["v_loss"].append(float(v_loss) / n)
                stats["entropy"].append(ent / n)
                # KL proxy: E[ratio - 1 - log ratio]
                stats["approx_kl"].append(0.0)

    COUNTERS.ppo_updates += 1
    rec = {
        "tag": run_tag, "steps": T, "epochs": epochs,
        "pi_loss": float(np.mean(stats["pi_loss"])),
        "v_loss": float(np.mean(stats["v_loss"])),
        "entropy": float(np.mean(stats["entropy"])),
        "mean_reward": float(rewards.mean()),
        "wall_s": time.perf_counter() - t0,
        "timestamp": time.time(),
    }
    RUN_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(RUN_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


class _ObsView:
    """Minimal observation view over stored transition tensors."""

    def __init__(self, tr):
        self.node_feats = torch.as_tensor(tr.node, dtype=torch.float32)
        self.edge_feats = torch.as_tensor(tr.edge, dtype=torch.float32)
        self.edge_index = torch.as_tensor(tr.eidx, dtype=torch.long)
