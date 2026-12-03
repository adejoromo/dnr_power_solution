"""Training loop driver: collect rollouts, PPO update, repeat (ALG 11-12).

Minimal by design - the curriculum (ALG 15), replay (ALG 13), BC warm start
(ALG 14) and frozen evaluation (ALG 16) plug into this loop later. Training
statistics are appended to the run log; only the frozen suite defines
success (Concept C17), which arrives with ALG 16.
"""
from __future__ import annotations

import torch

from dnr.env.graph_env import GraphDNREnv
from dnr.models.policy import LoopGateMoE
from dnr.training.ppo import ppo_update
from dnr.training.sampler import collect_rollout


def train(env: GraphDNREnv, policy: LoopGateMoE, iterations: int = 50,
          steps_per_iter: int = 30, lr: float = 3e-4, epochs: int = 4,
          seed: int = 0, log_every: int = 5) -> list[dict]:
    torch.manual_seed(seed)
    env.reset()
    history = []
    for it in range(1, iterations + 1):
        store = collect_rollout(env, policy, steps_per_iter)
        rec = ppo_update(store, policy, lr=lr, epochs=epochs,
                         run_tag=f"iter{it}")
        rewards = [t.reward for t in store]
        rec["iter"] = it
        rec["mean_rollout_reward"] = sum(rewards) / len(rewards)
        history.append(rec)
        if log_every and it % log_every == 0:
            print(f"iter {it:3d}: reward {rec['mean_rollout_reward']:+.4f}  "
                  f"pi_loss {rec['pi_loss']:+.4f}  v_loss {rec['v_loss']:.4f}  "
                  f"entropy {rec['entropy']:.3f}")
    return history
