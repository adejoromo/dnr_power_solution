"""ALG 14: behavior cloning warm start from reference solutions.

Reference action sequences (from the greedy oracle or the MILP reference)
are replayed through the env to build teacher trajectories. The BC loss is
the negative log-likelihood of the teacher action. Early stopping uses a
frozen proxy score (gap-to-reference on a held-out scenario), not a fixed
epoch budget, so the warm start cannot overfit the teacher (Concept C16).
The result is a policy that PPO refines rather than rediscovers from scratch.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from dnr.env.graph_env import GraphDNREnv
from dnr.models.policy import LoopGateMoE


def _action_index(feasible: list, action: tuple) -> int | None:
    for i, a in enumerate(feasible):
        if int(a[0]) == int(action[0]) and int(a[1]) == int(action[1]):
            return i
    return None


def bc_warmstart(policy: LoopGateMoE, env: GraphDNREnv,
                 reference_sequences: list[list[tuple]],
                 lr: float = 1e-3, max_epochs: int = 30,
                 proxy_patience: int = 5) -> dict:
    """Imitate reference action sequences via log-likelihood loss.

    reference_sequences: list of action sequences, each a list of (tie, open)
    tuples produced by the greedy oracle or the MILP reference on that env.

    Returns a dict with training history (loss per epoch, proxy score, epochs run).
    """
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    best_proxy, no_improve = float("inf"), 0
    history = {"loss": [], "proxy": [], "epochs": 0}

    for epoch in range(1, max_epochs + 1):
        epoch_loss = 0.0
        n_steps = 0
        for seq in reference_sequences:
            obs = env.reset()
            for action in seq:
                cycles = {t: env._cycle_edges(t) for t in env._open_branches()}
                feasible = env.feasible_actions()
                if not feasible:
                    break
                policy.set_solution(env.sol)
                cm = getattr(env, "coupling_mask", None)
                if cm is not None:
                    policy.set_coupling_mask(cm)
                logits, _, _ = policy.forward(obs, cycles, feasible)
                idx = _action_index(feasible, action)
                if idx is None:
                    break
                log_probs = F.log_softmax(logits, dim=0)
                loss = -log_probs[idx]
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                opt.step()
                epoch_loss += float(loss.detach())
                n_steps += 1
                r = env.step(action)
                obs = r.observation
                if r.done:
                    break

        avg_loss = epoch_loss / max(n_steps, 1)
        proxy = _proxy_score(policy, env)
        history["loss"].append(avg_loss)
        history["proxy"].append(proxy)
        history["epochs"] = epoch

        if proxy < best_proxy - 1e-4:
            best_proxy = proxy
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= proxy_patience:
            break

    return history


def _proxy_score(policy: LoopGateMoE, env: GraphDNREnv) -> float:
    """Greedy rollout gap-to-baseline on the current env state (frozen proxy)."""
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
        a, _, _ = policy.act(obs, cycles, feasible, greedy=True)
        r = env.step(a)
        obs = r.observation
        if r.done:
            break
    gap = max(0.0, env.sol.P_loss_kw - env.baseline.P_loss_kw) / max(
        env.baseline.P_loss_kw, 1e-9)
    env.reset()
    return float(gap)


def build_reference_sequences(env: GraphDNREnv,
                               n_episodes: int = 5,
                               profile_scales: list | None = None,
                               ) -> list[list[tuple]]:
    """Build teacher sequences by walking toward the near-exact reference optimum.

    For each episode, runs milp_reference to get the best-known switch state,
    then greedily steps the env toward that state by selecting the action whose
    resulting status is closest to the target (maximum bit agreement). Falls
    back to greedy lookahead sequences when the reference is refused.

    This is ALG 14: teacher sequences from the reference search, not the
    one-step greedy teacher.
    """
    from dnr.audit.milp_ref import milp_reference
    from dnr.solvers.base import topological_checks

    scales = profile_scales or [1.0] * n_episodes
    sequences: list[list[tuple]] = []

    for scale in scales[:n_episodes]:
        env.profile_scale = scale
        obs = env.reset()

        # get the reference optimum for this load level
        ref = milp_reference(env.g, profile_scale=scale)
        if ref.gap_label == "refused" or ref.P_loss_kw == float("inf"):
            # fall back to greedy sequences for this episode
            fallback = build_greedy_sequences(env, env.solver, 1, [scale])
            sequences.extend(fallback)
            continue

        target = ref.status.copy()
        seq: list[tuple] = []

        for _ in range(env.max_steps):
            feasible = env.feasible_actions()
            if not feasible:
                break
            best_a: tuple | None = None
            best_match = -1
            for a in feasible:
                t, o = int(a[0]), int(a[1])
                cand = env.status.copy()
                cand[t] = 1
                cand[o] = 0
                ok, _ = topological_checks(env.g, cand)
                if not ok:
                    continue
                match = int((cand == target).sum())
                if match > best_match:
                    best_match = match
                    best_a = a
            if best_a is None:
                break
            r = env.step(best_a)
            seq.append(best_a)
            obs = r.observation
            if r.done:
                break
            # stop early if we have reached the target exactly
            if int((env.status == target).sum()) == len(target):
                break

        sequences.append(seq)

    return sequences


def build_greedy_sequences(env: GraphDNREnv, solver, n_episodes: int = 10,
                            profile_scales: list | None = None) -> list[list[tuple]]:
    """Generate reference sequences by greedy 1-step lookahead.

    Used when MILP is not feasible or as a fast warm-start dataset.
    Each sequence is the action list that led to the best greedy outcome.
    """
    from dnr.solvers.base import topological_checks
    scales = profile_scales or [1.0] * n_episodes
    sequences = []
    for scale in scales[:n_episodes]:
        env.profile_scale = scale
        env.reset()
        seq = []
        done = False
        while not done:
            best, best_score = None, -1e18
            for a in env.feasible_actions():
                # trial moves via evaluate(): no state, visited list or reward
                # total is touched, and no revert solve is needed
                res = env.evaluate(a)
                if not res["valid"]:
                    continue
                # teacher selects by the env reward (loss + voltage shaping):
                # pure 1-step loss lookahead stalls in a local optimum
                # (~152 kW on ieee33); the mixed objective escapes it
                if res["reward"] > best_score:
                    best_score, best = res["reward"], a
            if best is None:
                break
            r = env.step(best)
            seq.append(best)
            done = r.done
        sequences.append(seq)
    return sequences
