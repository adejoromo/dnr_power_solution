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


def gae(rewards: np.ndarray, values: np.ndarray, dones: np.ndarray,
        gamma: float = 0.95, lam: float = 0.95) -> tuple:
    """Generalized Advantage Estimation (ALG 12, Concept C10).

    A_t = sum_{l=0}^{inf} (gamma * lam)^l * delta_{t+l}
    where delta_t = r_t + gamma * V_{t+1} * (1 - done_t) - V_t

    Parameters
    ----------
    rewards : (T,) scalar reward per step
    values  : (T,) baseline value estimates V(s_t) from the critic
    dones   : (T,) episode boundary flags
    gamma   : discount factor
    lam     : GAE lambda (0 = TD(0), 1 = Monte Carlo)

    Returns
    -------
    advantages : (T,) GAE advantage estimates, normalized
    returns    : (T,) discounted lambda-returns (target for the value head)
    """
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float64)
    last_gae = 0.0
    for t in reversed(range(T)):
        next_v = values[t + 1] if t + 1 < T and not dones[t] else 0.0
        delta = rewards[t] + gamma * next_v - values[t]
        last_gae = delta + gamma * lam * (0.0 if dones[t] else last_gae)
        adv[t] = last_gae
    returns = adv + values
    return adv, returns


def gae_multi_objective(components: np.ndarray, values_per_obj: np.ndarray,
                        dones: np.ndarray,
                        gamma: float = 0.95, lam: float = 0.95) -> tuple:
    """GAE applied independently to each reward objective.

    components      : (T, n_obj) per-objective reward components
    values_per_obj  : (T, n_obj) per-head value estimates
    dones           : (T,) episode boundaries

    Returns
    -------
    adv_total  : (T,) summed advantage across objectives (for the policy loss)
    R_comp     : (T, n_obj) per-objective lambda-returns (for each value head)
    """
    T, n_obj = components.shape
    R_comp = np.zeros((T, n_obj), dtype=np.float64)
    adv_total = np.zeros(T, dtype=np.float64)
    for obj in range(n_obj):
        adv_obj, ret_obj = gae(
            components[:, obj], values_per_obj[:, obj], dones,
            gamma=gamma, lam=lam)
        R_comp[:, obj] = ret_obj
        adv_total += adv_obj          # sum advantages across objectives
    return adv_total, R_comp


def ppo_update(store, policy: "LoopGateMoE", lr: float = 3e-4,
               clip: float = 0.2, epochs: int = 4, mb_size: int = 64,
               gamma: float = 0.95, lam: float = 0.95,
               c1: float = 0.5, c2: float = 0.01,
               run_tag: str = "train") -> dict:
    from dnr.report.profiler import COUNTERS
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    T = len(store)
    if T == 0:
        return {}

    comps    = np.array([t.reward_comp for t in store], dtype=np.float64)
    rewards  = np.array([t.reward for t in store], dtype=np.float64)
    dones    = np.array([t.done for t in store], dtype=bool)
    logp_old = np.array([t.logp for t in store])
    values_old = np.array([t.values for t in store])          # (T, 4)
    action_idx = np.array([t.action_idx for t in store])

    # GAE advantage estimation (ALG 12 / Concept C10)
    # Uses per-objective value heads for multi-objective advantage
    A, R_comp = gae_multi_objective(comps, values_old, dones,
                                     gamma=gamma, lam=lam)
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
                stats["entropy"].append(float(ent.detach()) / n)
                # KL approximation: E[ratio - 1 - log ratio] (monitored, not used)
                with torch.no_grad():
                    kl = float((ratio.detach() - 1 - torch.log(ratio.detach() + 1e-9)).mean())
                stats["approx_kl"].append(kl)

    COUNTERS.ppo_updates += 1
    rec = {
        "tag": run_tag, "steps": T, "epochs": epochs,
        "pi_loss": float(np.mean(stats["pi_loss"])),
        "v_loss":  float(np.mean(stats["v_loss"])),
        "entropy": float(np.mean(stats["entropy"])),
        "mean_reward": float(rewards.mean()),
        "gae_lam": lam,
        "wall_s":  time.perf_counter() - t0,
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
