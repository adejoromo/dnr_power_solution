"""ALG 11: rollout collection across environments.

Collects trajectories with the current policy: every transition stores the
observation tensors, the feasible action list of that step, the action
index, its log-probability, the per-objective value estimates, and the
per-objective reward components (which the multi-head critic of ALG 12
regresses). Every solved power flow is an asset: transitions are also
appended to the persistent replay store (ALG 13, hooked separately).
"""
from __future__ import annotations

import numpy as np
import torch

from dnr.models.policy import LoopGateMoE, OBJECTIVES


class Transition:
    __slots__ = ("node", "edge", "eidx", "cycles", "feasible", "action_idx",
                 "logp", "values", "reward_comp", "reward", "done")

    def __init__(self, node, edge, eidx, cycles, feasible, action_idx,
                 logp, values, reward_comp, reward, done):
        self.node = node
        self.edge = edge
        self.eidx = eidx
        self.cycles = cycles
        self.feasible = feasible
        self.action_idx = action_idx
        self.logp = logp
        self.values = values
        self.reward_comp = reward_comp
        self.reward = reward
        self.done = done


def collect_rollout(env, policy: LoopGateMoE, n_steps: int,
                     greedy: bool = False) -> list[Transition]:
    """Runs the env for n_steps decisions, recording everything PPO needs.

    On episode end (or when no actions remain) the env is reset, which also
    zeroes the replay-friendly bookkeeping for the next episode.
    """
    from dnr.report.profiler import COUNTERS
    store: list[Transition] = []
    obs = env.observation()
    steps = 0
    while steps < n_steps:
        cycles = {t: env._cycle_edges(t) for t in env._open_ties()}
        feasible = env.feasible_actions()
        if not feasible:
            obs = env.reset()
            continue
        COUNTERS.env_steps += 1
        policy.set_solution(env.sol)
        # pass coupling mask so the policy applies structural safety (ALG 10 / C7)
        cm = getattr(env, "coupling_mask", None)
        if cm is not None:
            policy.set_coupling_mask(cm)
        logits, values, _ = policy.forward(obs, cycles, feasible)
        if greedy:
            action_idx = int(torch.argmax(logits))
        else:
            action_idx = int(torch.multinomial(
                torch.softmax(logits, dim=0), 1))
        logp = float(torch.log_softmax(logits, dim=0).detach()[action_idx])

        r = env.step(feasible[action_idx])
        comp = r.info.get("reward_components") or {
            "d_loss": 0.0, "d_vmin": 0.0, "band": 0.0, "switch_cost": 0.0}
        store.append(Transition(
            node=obs.node_feats.copy(), edge=obs.edge_feats.copy(),
            eidx=obs.edge_index.copy(), cycles={k: list(v) for k, v in cycles.items()},
            feasible=list(feasible), action_idx=action_idx, logp=logp,
            values=values.detach().cpu().numpy().copy(),
            reward_comp=[comp[o] for o in OBJECTIVES],
            reward=float(r.reward), done=bool(r.done)))
        steps += 1
        if r.done:
            obs = env.reset()
        else:
            obs = r.observation
    return store
