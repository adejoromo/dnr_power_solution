"""ALG 7-8: GraphDNREnv - the physics-facing contract of the learning system.

Reset applies a scenario (network + profile point) and solves the baseline;
step executes one loop exchange (close one open tie, open one closed branch
on its cycle), validates radiality structurally before any physics, applies
the shaped multi-objective reward of Concept C13 and terminates by step
budget or stall. The 0.95-1.05 band is owned here - the single source of
truth (Concept C3). Invalid actions never change the state.

Action space (Concept C5/C6): for each currently-open tie, closing it with
any closed branch on its cycle (the unique closed-graph path between the
tie endpoints) is a valid exchange - the matroid basis exchange property
guarantees the result is again a spanning tree.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque

import numpy as np

from dnr.schema.graph import GraphData
from dnr.solvers.base import Solution, topological_checks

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


@dataclass
class StepResult:
    observation: GraphData
    reward: float
    done: bool
    info: dict


@dataclass
class RewardWeights:
    w_loss: float = 1.0                  # normalized loss improvement
    w_vmin: float = 10.0                 # absolute v_min improvement (pu)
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
        self.w = weights or RewardWeights()
        self.max_steps = max_steps
        self.patience = patience
        self.profile_scale = profile_scale
        self.seed = seed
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
        """Closed-graph path (branch indices) between the endpoints of tie t."""
        src, dst = int(self.g.edge_index[0, t]), int(self.g.edge_index[1, t])
        closed_adj: dict[int, list[tuple[int, int]]] = {}
        for e in range(self.g.n_edges):
            if self.status[e] == 1:
                a, b = int(self.g.edge_index[0, e]), int(self.g.edge_index[1, e])
                closed_adj.setdefault(a, []).append((b, e))
                closed_adj.setdefault(b, []).append((a, e))
        parent = {src: (None, None)}
        q = deque([src])
        while q:
            u = q.popleft()
            for (w, e) in closed_adj.get(u, []):
                if w not in parent:
                    parent[w] = (u, e)
                    q.append(w)
        if dst not in parent:
            return []                        # endpoints disconnected: dead tie
        edges, cur = [], dst
        while parent[cur][0] is not None:
            edges.append(parent[cur][1])
            cur = parent[cur][0]
        return edges

    def _open_ties(self) -> list[int]:
        return [int(t) for t in self.g.tie_mask if self.status[t] == 0]

    # ------------------------------------------------------------ ALG 7

    def reset(self, scenario: Scenario | None = None) -> GraphData:
        if scenario is not None:
            self.g0 = scenario.graph
            self.profile_scale = scenario.profile_scale
            self.seed = scenario.seed
            self.band = scenario.graph.meta.v_band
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
        return self.observation()

    # ------------------------------------------------------------ ALG 8

    def feasible_actions(self) -> list[tuple[int, int]]:
        """(tie, open-candidate) pairs; every pair keeps radiality (C6)."""
        actions = []
        for t in self._open_ties():
            for e in self._cycle_edges(t):
                actions.append((t, e))
        return actions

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

    def step(self, action) -> StepResult:
        COUNTERS.env_steps += 1
        t, o = int(action[0]), int(action[1])

        # structural preconditions: t must be an open tie, o a closed branch
        if not (t in self._open_ties() and self.status[o] == 1
                and o in self._cycle_edges(t)):
            return StepResult(
                self.observation(), self.w.r_invalid, False,
                {"reason": f"invalid action ({t},{o})",
                 "invalid": True})

        cand = self.status.copy()
        cand[t] = 1
        cand[o] = 0
        valid, why = topological_checks(self.g, cand)
        if not valid:                        # defensive: cycle pairs are safe
            return StepResult(
                self.observation(), self.w.r_invalid, False,
                {"reason": why, "invalid": True})

        sol = self.solver.solve(self.g, cand)
        if not sol.converged:
            return StepResult(
                self.observation(), self.w.r_invalid, False,
                {"reason": "power flow diverged", "invalid": True})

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

        improved = r > 1e-4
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
        if not self._open_ties():
            done = True

        info = {
            "sol": sol, "status": cand.tolist(),
            "d_loss": d_loss, "band_frac": band_frac,
            "reward_components": comp,
            "P_loss_kw": sol.P_loss_kw, "v_min": sol.v_min,
            "steps": self.step_count, "improved": improved,
        }
        return StepResult(self.observation(), r, done, info)
