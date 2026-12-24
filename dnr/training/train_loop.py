"""Training loop driver: collect rollouts, PPO update, repeat (ALG 11-12).

ALG 13-16 plug into this loop: the replay store accumulates transitions
across iterations, BC warm start pre-fills the policy from greedy reference
sequences, the curriculum controls which network/profile the env presents,
and the frozen eval suite with the append-only archive defines success
(Concept C17). Training statistics are appended to the run log but the
final answer always comes from the archive.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dnr.env.graph_env import GraphDNREnv, RewardWeights, Scenario as EnvScenario
from dnr.models.policy import LoopGateMoE
from dnr.training.ppo import ppo_update
from dnr.training.replay import ReplayStore
from dnr.training.sampler import collect_rollout
from dnr.training.bc_warmstart import (bc_warmstart as bc_warmstart_fn,
                                        build_greedy_sequences,
                                        build_reference_sequences)
from dnr.training.curriculum import Curriculum
from dnr.training.eval_suite import (run_eval_suite, archive_update,
                                      eval_summary, build_reference_map)

ROOT = Path(__file__).resolve().parents[2]


def _replay_bc_update(policy: LoopGateMoE, replay: ReplayStore,
                      lr: float, batch_size: int = 8) -> float | None:
    transitions, weights = replay.sample(batch_size)
    if not transitions:
        return None

    from types import SimpleNamespace
    from dnr.training.ppo import _ObsView

    losses = []
    sample_weights = []
    IS_CAP = 5.0          # ALG 13: clip the importance ratio to bound variance
    for tr, weight in zip(transitions, weights):
        cycles = {int(t): [int(e) for e in edges]
                  for t, edges in tr.cycles.items()}
        tie_count = tr.tie_count or int(sum(edge[3] for edge in tr.edge))
        # legacy records without a tie list or voltages cannot be re-evaluated
        # under the inputs they were taken with, so they are skipped
        if (tie_count != policy.K or not tr.feasible or not tr.tie_mask
                or not tr.sol_v):
            continue
        feasible = [tuple(map(int, pair)) for pair in tr.feasible]
        if not 0 <= tr.action_idx < len(feasible):
            raise ValueError("replay transition has an invalid action index")
        volts = np.array([complex(re, im) for re, im in tr.sol_v])
        policy.set_solution(SimpleNamespace(V=volts))
        obs = _ObsView(tr)
        logits, _, _ = policy.forward(obs, cycles, feasible)
        logp_now = F.log_softmax(logits, dim=0)[tr.action_idx]
        # ALG 13 step 6: importance ratio pi_current / pi_behaviour, from the
        # log-probability stored at collection time; detached, so it reweights
        # the update rather than being optimised itself
        ratio = float(torch.exp(logp_now.detach() - tr.logp).clamp(max=IS_CAP))
        losses.append(-logp_now)
        sample_weights.append(float(weight) * ratio)

    if not losses:
        return None

    optimizer = torch.optim.Adam(policy.parameters(), lr=lr * 0.1)
    loss = torch.stack(losses)
    weights_t = torch.as_tensor(sample_weights, dtype=loss.dtype,
                                device=loss.device)
    weighted_loss = (loss * weights_t).sum() / weights_t.sum().clamp_min(1e-8)
    optimizer.zero_grad()
    weighted_loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
    optimizer.step()
    return float(weighted_loss.detach())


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
               env_factory=None, bc_warmstart: bool = True,
               stages=None, replay_path=None, archive_path=None,
               eval_log_path=None, reference_budget: int = 2000,
               suite=None) -> list[dict]:
    """Full training loop with BC warm start, replay, curriculum, and eval.

    bc_warmstart=False skips ALG 14 (used by arms whose YAML sets it off).
    stages / replay_path / archive_path / eval_log_path let a run keep its own
    curriculum and its own files (a run folder) instead of the global ones.
    """
    torch.manual_seed(seed)

    # --- ALG 14: BC warm start from reference sequences (ALG 14: reference
    # search teacher, not greedy teacher - closer to the true optimum)
    if bc_warmstart:
        print("Building reference sequences for BC warm start...")
        try:
            seqs = build_reference_sequences(
                env, n_episodes=5,
                profile_scales=[0.75, 1.0, 1.0, 1.25, 1.0])
            print(f"  reference sequences: {len(seqs)} episodes")
        except Exception as e:
            # fall back to greedy if reference building fails (e.g. no MILP)
            print(f"  reference sequences failed ({e}), using greedy fallback")
            seqs = build_greedy_sequences(env, env.solver, n_episodes=5,
                                          profile_scales=[0.75, 1.0, 1.0, 1.25, 1.0])
        bc_hist = bc_warmstart_fn(policy, env, seqs, lr=lr * 2,
                                  max_epochs=10, proxy_patience=3)
        print(f"BC warm start: {bc_hist['epochs']} epochs, "
              f"final loss {bc_hist['loss'][-1]:.4f}")

    # --- ALG 13: persistent replay store
    replay = ReplayStore(path=replay_path, max_size=10_000)
    replay.load()

    # --- ALG 15: curriculum
    curriculum = Curriculum(stages=stages, rng_seed=seed)

    graph_cache = {}

    def next_training_scenario():
        scenario = curriculum.next_scenario()
        if scenario.network_id not in graph_cache:
            if env_factory is not None:
                scenario_env = env_factory(
                    scenario.network_id, 1.0, scenario.seed)
                graph_cache[scenario.network_id] = scenario_env.g0
            else:
                from dnr.io.registry import get_catalog
                graph_cache[scenario.network_id] = get_catalog().graph(
                    scenario.network_id)
        return EnvScenario(
            graph=graph_cache[scenario.network_id],
            profile_scale=scenario.profile_scale,
            seed=scenario.seed,
            network_id=scenario.network_id,
            switch_cost=scenario.switch_cost)

    env.reset(next_training_scenario())
    # SA reference per frozen-suite scenario: gives eval gaps and drives
    # curriculum promotion (cached on disk, so this is paid once per network)
    reference_map = (build_reference_map(env_factory, budget=reference_budget,
                                         suite=suite)
                     if env_factory is not None and eval_every else None)
    history = []
    for it in range(1, iterations + 1):
        store = collect_rollout(
            env, policy, steps_per_iter,
            reset_scenario=next_training_scenario)
        replay.add_from_store(store, policy_version=it)
        replay.save()
        rec = ppo_update(store, policy, lr=lr, epochs=epochs,
                         run_tag=f"{arm}_iter{it}")
        replay_loss = _replay_bc_update(policy, replay, lr=lr)
        if replay_loss is not None:
            rec["replay_bc_loss"] = replay_loss
        rewards = [t.reward for t in store]
        rec["iter"] = it
        rec["mean_rollout_reward"] = float(np.mean(rewards))
        rec["replay_size"] = len(replay)

        mean_r = rec["mean_rollout_reward"]
        rec["curriculum"] = curriculum.status()

        history.append(rec)
        if log_every and it % log_every == 0:
            print(f"iter {it:3d}: reward {mean_r:+.4f}  "
                  f"pi_loss {rec['pi_loss']:+.4f}  "
                  f"entropy {rec['entropy']:.3f}  "
                  f"stage {rec['curriculum']['stage']}")

        # --- ALG 16: frozen eval + archive; ALG 15: promotion is decided here
        if eval_every and it % eval_every == 0 and env_factory is not None:
            print(f"  -> eval at iter {it}...")
            results = run_eval_suite(policy, env_factory,
                                     reference_map=reference_map,
                                     policy_version=it, suite=suite,
                                     log_path=eval_log_path)
            # promote on the frozen in-distribution gap to the reference,
            # never on training rollout reward (ALG 15 step 7, C14)
            gaps = [r.gap_to_reference for r in results
                    if r.axis == "in_distribution"
                    and r.gap_to_reference is not None]
            if gaps:
                curriculum.try_promote(float(np.mean(gaps)))
            rec["curriculum"] = curriculum.status()
            summary = eval_summary(results)
            status_map = {
                f"{res.network}:{res.profile_scale}:{res.seed}": res.status
                for res in results
            }
            rec["eval_summary"] = summary
            added = archive_update(results, status_map,
                                   policy_version=it, provenance=arm,
                                   path=archive_path)
            print(f"     overall gap: {summary['overall']:.4f}  "
                  f"archive +{len(added)}")

    return history
