"""ALG 7-8: GraphDNREnv - the physics-facing contract of the learning system.

Reset applies a scenario (network + profile point) and solves the baseline;
step executes one loop exchange (close one open branch, open one closed branch
on its cycle), validates radiality structurally before any physics, applies
the shaped multi-objective reward of Concept C13 and terminates by step
budget or stall. The 0.95-1.05 band is owned here - the single source of
truth (Concept C3). Invalid actions never change the state.

Action space (Concept C5/C6, revised): any open branch (tie or regular) may
be closed, and any closed branch on its cycle (the unique closed-graph path
between its endpoints) may be opened. The matroid basis exchange property
guarantees the result is again a spanning tree. The reference optimiser
searches the same move set.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from collections import deque

import numpy as np

from dnr.schema.graph import GraphData
from dnr.solvers.base import (Solution, cycle_edges, feasible_pairs,
                               open_branches, topological_checks)

try:
    from dnr.report.profiler import COUNTERS
except ImportError:            # profiler optional for the env core
    class _C:
        env_steps = 0
        solver_calls = 0
        def snapshot(self):
            return {"env_steps": self.env_steps}
    COUNTERS = _C()


@dataclass
class Scenario:
    """A dataset is an environment definition (Concept C14)."""
    graph: GraphData
    profile_scale: float = 1.0          # multiplies base loads
    seed: int = 0
    network_id: str = ""
    switch_cost: float | None = None


@dataclass
class StepResult:
    observation: GraphData
    reward: float
    done: bool
    info: dict


@dataclass
class RewardWeights:
    w_loss: float = 1.0                  # normalized loss improvement
    w_vmin: float = 5.0                  # absolute v_min improvement (pu)
    w_band: float = 0.5                  # fraction of buses inside the band
    c_switch: float = 0.01               # cost per switch pair operation
    r_invalid: float = -1.0              # fixed penalty, state unchanged


class GraphDNREnv:
    def __init__(self, graph: GraphData, solver,
                 weights: RewardWeights | None = None,
                 max_steps: int = 15, patience: int = 3,
                 profile_scale: float = 1.0, seed: int = 0):
        self.g0 = graph                       # pristine graph (base loads)
        self.solver = solver
        # own copy: reset() writes the scenario's switch cost into it, and a
        # caller's weights object must not change under other environments
        self.w = replace(weights) if weights is not None else RewardWeights()
        self.max_steps = max_steps
        self.patience = patience
        self.profile_scale = profile_scale
        self.seed = seed
        self.network_id = ""
        # band: single source of truth lives in meta (Concept C3)
        self.band = graph.meta.v_band

    # ------------------------------------------------------------ helpers

    def _scaled_graph(self) -> GraphData:
        g = GraphData(**{k: getattr(self.g0, k) for k in self.g0.__dataclass_fields__})
        g.node_feats = self.g0.node_feats.copy()
        g.node_feats[:, 1] *= self.profile_scale
        g.node_feats[:, 2] *= self.profile_scale
        g.status = self.g0.status.copy()
        return g

    def _cycle_edges(self, t: int) -> list[int]:
        return cycle_edges(self.g, self.status, t)

    def _open_branches(self) -> list[int]:
        """Open branches = the loop-closing candidates (K of them)."""
        return open_branches(self.g, self.status)

    # ------------------------------------------------------------ ALG 7

    def reset(self, scenario: Scenario | None = None) -> GraphData:
        if scenario is not None:
            self.g0 = scenario.graph
            self.profile_scale = scenario.profile_scale
            self.seed = scenario.seed
            self.band = scenario.graph.meta.v_band
            if scenario.network_id:
                self.network_id = scenario.network_id
            if scenario.switch_cost is not None:
                self.w.c_switch = scenario.switch_cost
        self.g = self._scaled_graph()
        self.status = self.g.status.copy()
        sol = self.solver.solve(self.g, self.status)
        assert sol.valid, f"baseline config invalid: {sol.reason}"
        self.sol = sol
        self.baseline = sol
        self.step_count = 0
        self.steps_since_improvement = 0
        self.episode_reward = 0.0
        self.visited: list[dict] = [self._record(sol, self.status.copy())]
        # compute and cache the coupling mask (ALG 3 / Concept C7)
        # so the policy can apply structural safety at every forward pass
        from dnr.schema.loops import find_fundamental_loops
        ls = find_fundamental_loops(self.g)
        self.loop_structure = ls
        self.coupling_mask = ls.coupling_mask    # (K, K) int array
        return self.observation()

    # ------------------------------------------------------------ ALG 8

    def feasible_actions(self) -> list[tuple[int, int]]:
        """(tie, open-candidate) pairs; every pair keeps radiality (C6)."""
        return feasible_pairs(self.g, self.status)

    def _record(self, sol, status) -> dict:
        return {
            "status": status.tolist(),
            "P_loss_kw": sol.P_loss_kw,
            "v_min": sol.v_min,
            "band_fraction": sol.band_fraction,
        }

    def observation(self) -> GraphData:
        """GraphData with V_mag overwritten from the latest solve."""
        g = GraphData(**{k: getattr(self.g, k) for k in self.g.__dataclass_fields__})
        g.node_feats = self.g.node_feats.copy()
        g.node_feats[:, 0] = np.abs(self.sol.V)
        g.status = self.status.copy()
        return g

    def _is_structural_exchange(self, t: int, o: int) -> bool:
        """Structural precondition of an exchange (the action-space rule).

        t must be an open branch (tie or regular) and o a closed branch on
        t's cycle. This is the single place the move set is enforced; it
        matches feasible_pairs in dnr/solvers/base.py.
        """
        return bool(self.status[t] == 0 and self.status[o] == 1
                    and o in self._cycle_edges(t))

    def evaluate(self, action) -> dict:
        """Outcome of one exchange WITHOUT changing the environment state.

        Returns {"valid": bool, "reason", "status", "sol", "reward",
        "d_loss", "band_frac", "reward_components", "improved"}. Used by
        step() and by the greedy teacher, so trial moves never touch the
        episode bookkeeping (visited, reward total, step count).
        """
        t, o = int(action[0]), int(action[1])
        if not self._is_structural_exchange(t, o):
            return {"valid": False, "reason": f"invalid action ({t},{o})"}

        cand = self.status.copy()
        cand[t] = 1
        cand[o] = 0
        valid, why = topological_checks(self.g, cand)
        if not valid:                        # defensive: cycle pairs are safe
            return {"valid": False, "reason": why}

        sol = self.solver.solve(self.g, cand)
        if not sol.converged:
            return {"valid": False, "reason": "power flow diverged"}

        # shaped multi-objective reward (Concept C13)
        d_loss = (self.sol.P_loss_kw - sol.P_loss_kw) / max(self.baseline.P_loss_kw, 1e-9)
        d_vmin = sol.v_min - self.sol.v_min
        band_frac = sol.band_fraction
        r = (self.w.w_loss * d_loss + self.w.w_vmin * d_vmin
             + self.w.w_band * band_frac - self.w.c_switch)
        # per-objective components for the multi-head critic (ALG 10/12)
        comp = {
            "d_loss": self.w.w_loss * d_loss,
            "d_vmin": self.w.w_vmin * d_vmin,
            "band": self.w.w_band * band_frac,
            "switch_cost": -self.w.c_switch,
        }
        # sanity: components must sum to the total reward
        _comp_sum = sum(comp.values())
        assert abs(_comp_sum - r) < 1e-9, (
            f"reward components {_comp_sum:.9f} != total {r:.9f}")
        # stall rule is loss-based: the episode goal is loss reduction
        # (v_min is a constraint; reward may still credit it)
        improved = sol.P_loss_kw < self.sol.P_loss_kw - 1e-6
        return {"valid": True, "reason": "ok", "status": cand, "sol": sol,
                "reward": r, "d_loss": d_loss, "band_frac": band_frac,
                "reward_components": comp, "improved": improved}

    def step(self, action) -> StepResult:
        COUNTERS.env_steps += 1
        res = self.evaluate(action)
        if not res["valid"]:
            return StepResult(
                self.observation(), self.w.r_invalid, False,
                {"reason": res["reason"], "invalid": True})

        cand, sol, r = res["status"], res["sol"], res["reward"]
        improved = res["improved"]
        self.steps_since_improvement = 0 if improved else self.steps_since_improvement + 1
        self.step_count += 1
        self.status = cand
        self.g.status = cand
        self.sol = sol
        self.episode_reward += r
        self.visited.append(self._record(sol, cand.copy()))

        done = (self.step_count >= self.max_steps
                or self.steps_since_improvement >= self.patience)
        # no more open ties left also ends the episode
        if not self._open_branches():
            done = True

        info = {
            "sol": sol, "status": cand.tolist(),
            "d_loss": res["d_loss"], "band_frac": res["band_frac"],
            "reward_components": res["reward_components"],
            "P_loss_kw": sol.P_loss_kw, "v_min": sol.v_min,
            "steps": self.step_count, "improved": improved,
        }
        return StepResult(self.observation(), r, done, info)
