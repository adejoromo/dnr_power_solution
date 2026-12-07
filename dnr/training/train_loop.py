"""Training loop driver: collect rollouts, PPO update, repeat (ALG 11-12).

ALG 13-16 plug into this loop: the replay store accumulates transitions
across iterations, BC warm start pre-fills the policy from greedy reference
sequences, the curriculum controls which network/profile the env presents,
and the frozen eval suite with the append-only archive defines success
(Concept C17). Training statistics are appended to the run log but the
final answer always comes from the archive.
"""
from __future__ import annotations

import numpy as np
import torch

from dnr.env.graph_env import GraphDNREnv, RewardWeights
from dnr.models.policy import LoopGateMoE
from dnr.training.ppo import ppo_update
from dnr.training.replay import ReplayStore
from dnr.training.sampler import collect_rollout
from dnr.training.bc_warmstart import bc_warmstart, build_greedy_sequences
from dnr.training.curriculum import Curriculum
from dnr.training.eval_suite import (run_eval_suite, archive_update,
                                      eval_summary)


def train(env: GraphDNREnv, policy: LoopGateMoE, iterations: int = 50,
          steps_per_iter: int = 30, lr: float = 3e-4, epochs: int = 4,
          seed: int = 0, log_every: int = 5) -> list[dict]:
    """Minimal training loop used by tests (no BC, no replay, no curriculum)."""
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


def train_full(env: GraphDNREnv, policy: LoopGateMoE,
               iterations: int = 100, steps_per_iter: int = 30,
               lr: float = 1e-3, epochs: int = 3,
               eval_every: int = 20, seed: int = 0,
               arm: str = "A3", log_every: int = 10,
               env_factory=None) -> list[dict]:
    """Full training loop with BC warm start, replay, curriculum, and eval."""
    torch.manual_seed(seed)

    # --- ALG 14: BC warm start from greedy reference sequences
    print("Building greedy reference sequences for BC warm start...")
    seqs = build_greedy_sequences(env, env.solver, n_episodes=5,
                                  profile_scales=[0.75, 1.0, 1.0, 1.25, 1.0])
    bc_hist = bc_warmstart(policy, env, seqs, lr=lr * 2,
                           max_epochs=10, proxy_patience=3)
    print(f"BC warm start: {bc_hist['epochs']} epochs, "
          f"final loss {bc_hist['loss'][-1]:.4f}")

    # --- ALG 13: persistent replay store
    replay = ReplayStore(max_size=10_000)

    # --- ALG 15: curriculum
    curriculum = Curriculum(rng_seed=seed)

    env.reset()
    history = []
    for it in range(1, iterations + 1):
        store = collect_rollout(env, policy, steps_per_iter)
        replay.add_from_store(store, "ieee33",
                              f"scale{env.profile_scale:.2f}", it)
        rec = ppo_update(store, policy, lr=lr, epochs=epochs,
                         run_tag=f"{arm}_iter{it}")
        rewards = [t.reward for t in store]
        rec["iter"] = it
        rec["mean_rollout_reward"] = float(np.mean(rewards))
        rec["replay_size"] = len(replay)
        rec["curriculum"] = curriculum.status()

        # promote curriculum if reward is improving
        mean_r = rec["mean_rollout_reward"]
        if mean_r > 0:
            curriculum.try_promote(max(0.0, 1.0 - mean_r))

        history.append(rec)
        if log_every and it % log_every == 0:
            print(f"iter {it:3d}: reward {mean_r:+.4f}  "
                  f"pi_loss {rec['pi_loss']:+.4f}  "
                  f"entropy {rec['entropy']:.3f}  "
                  f"stage {rec['curriculum']['stage']}")

        # --- ALG 16: frozen eval + archive
        if eval_every and it % eval_every == 0 and env_factory is not None:
            print(f"  -> eval at iter {it}...")
            results = run_eval_suite(policy, env_factory,
                                     policy_version=it)
            summary = eval_summary(results)
            status_map = {}
            rec["eval_summary"] = summary
            added = archive_update(results, status_map,
                                   policy_version=it, provenance=arm)
            print(f"     overall gap: {summary['overall']:.4f}  "
                  f"archive +{len(added)}")

    return history
