"""ALG 11: rollout collection across environments.

Collects trajectories with the current policy: every transition stores the
observation tensors, the feasible action list of that step, the action
index, its log-probability, the per-objective value estimates, and the
per-objective reward components (which the multi-head critic of ALG 12
regresses). Every solved power flow is an asset: transitions are also
appended to the persistent replay store (ALG 13, hooked separately).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from dnr.env.graph_env import Scenario
from dnr.models.policy import LoopGateMoE, OBJECTIVES


class Transition:
    __slots__ = ("node", "edge", "eidx", "cycles", "feasible", "action_idx",
                 "logp", "values", "next_values", "reward_comp", "reward",
                 "done", "network_id", "profile_id", "tie_count",
                 "tie_mask", "sol_v")

    def __init__(self, node, edge, eidx, cycles, feasible, action_idx,
                 logp, values, reward_comp, reward, done, network_id="",
                 profile_id="", next_values=None, tie_count=0,
                 tie_mask=None, sol_v=None):
        self.node = node
        self.edge = edge
        self.eidx = eidx
        self.cycles = cycles
        self.feasible = feasible
        self.action_idx = action_idx
        self.logp = logp
        self.values = values
        self.next_values = (np.zeros_like(values) if next_values is None
                            else next_values)
        self.reward_comp = reward_comp
        self.reward = reward
        self.done = done
        self.network_id = network_id
        self.profile_id = profile_id
        self.tie_count = tie_count
        # full tie list of the network (expert slots) and the bus voltages
        # the policy saw at this step (loop features use |V|)
        self.tie_mask = tie_mask
        self.sol_v = sol_v


def collect_rollout(env, policy: LoopGateMoE, n_steps: int,
                     greedy: bool = False,
                     reset_scenario: Callable[[], Scenario] | None = None
                     ) -> list[Transition]:
    """Runs the env for n_steps decisions, recording everything PPO needs.

    On episode end (or when no actions remain) the env is reset. An optional
    scenario provider selects the next curriculum environment at that point.
    """
    from dnr.report.profiler import COUNTERS
    store: list[Transition] = []
    obs = env.observation()
    steps = 0
    if env.g0.n_ties != policy.K:
        policy.reinit_heads(env.g0.n_ties,
                            new_coupling_mask=env.coupling_mask)

    def reset_env():
        scenario = reset_scenario() if reset_scenario else None
        next_obs = env.reset(scenario)
        if env.g0.n_ties != policy.K:
            policy.reinit_heads(env.g0.n_ties,
                                new_coupling_mask=env.coupling_mask)
        return next_obs

    while steps < n_steps:
        cycles = {t: env._cycle_edges(t) for t in env._open_branches()}
        feasible = env.feasible_actions()
        if not feasible:
            # the episode ends here: mark the last transition done so GAE does
            # not bootstrap across the reset
            if store and not store[-1].done:
                store[-1].done = True
            obs = reset_env()
            continue
        COUNTERS.env_steps += 1
        policy.set_solution(env.sol)
        # Keep the current network's coupling data available for attribution.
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

        # snapshot what the policy saw at this step, before env.step replaces
        # env.sol: PPO re-evaluates this transition with the same inputs.
        tie_mask = np.asarray(obs.tie_mask, dtype=np.int64).copy()
        sol_v = (None if env.sol is None or env.sol.V is None
                 else np.asarray(env.sol.V, dtype=complex).copy())
        r = env.step(feasible[action_idx])
        comp = r.info.get("reward_components") or {
            "d_loss": 0.0, "d_vmin": 0.0, "band": 0.0, "switch_cost": 0.0}
        store.append(Transition(
            node=obs.node_feats.copy(), edge=obs.edge_feats.copy(),
            eidx=obs.edge_index.copy(), cycles={k: list(v) for k, v in cycles.items()},
            feasible=list(feasible), action_idx=action_idx, logp=logp,
            values=values.detach().cpu().numpy().copy(),
            reward_comp=[comp[o] for o in OBJECTIVES],
            reward=float(r.reward), done=bool(r.done),
            network_id=env.network_id,
            profile_id=f"scale{env.profile_scale:.2f}",
            tie_count=env.g0.n_ties,
            tie_mask=tie_mask, sol_v=sol_v))
        steps += 1
        if r.done:
            obs = reset_env()
        else:
            obs = r.observation

    if store and not store[-1].done:
        cycles = {t: env._cycle_edges(t) for t in env._open_branches()}
        feasible = env.feasible_actions()
        if feasible:
            policy.set_solution(env.sol)
            cm = getattr(env, "coupling_mask", None)
            if cm is not None:
                policy.set_coupling_mask(cm)
            with torch.no_grad():
                _, next_values, _ = policy.forward(obs, cycles, feasible)
            store[-1].next_values = next_values.detach().cpu().numpy().copy()
    return store
