"""ALG 4: balanced forward-backward sweep power flow (the training oracle).

DistFlow sweeps on the radial tree (Concept C4): a backward pass aggregates
power from leaves to the slack, a forward pass updates voltages from the
slack to the leaves; both repeat until the voltage update is below tol.
Linear in E per sweep, deterministic, cheap enough to sit inside the
training loop. Every solve increments the profiler counters so the cost of
arriving at a configuration is measurable (SolutionEffort).
"""
from __future__ import annotations

import numpy as np

from dnr.report.profiler import COUNTERS

from .base import Solution, topological_checks


# bump when the numerics change: reference values are cached against it
SOLVER_VERSION = "bfs-balanced-1"


class BFSSweepSolver:
    """Balanced single-phase-equivalent sweep solver, all quantities per-unit."""

    def __init__(self, tol_v: float = 1e-7, tol_s: float = 1e-7,
                 max_sweeps: int = 100):
        self.tol_v = tol_v
        self.tol_s = tol_s
        self.max_sweeps = max_sweeps

    def solve(self, g, switch_states=None) -> Solution:
        COUNTERS.solver_calls += 1
        status = np.asarray(
            g.status if switch_states is None else switch_states, dtype=int)
        valid, reason = topological_checks(g, status)
        if not valid:
            return Solution(converged=False, valid=False, reason=reason)

        n = g.n_buses
        slack = g.bus_pos(g.meta.slack_bus)

        # ---- orient closed edges away from the slack (BFS order)
        closed = [i for i in range(g.n_edges) if status[i] == 1]
        adj: dict[int, list[tuple[int, int]]] = {}
        for e in closed:
            a, b = int(g.edge_index[0, e]), int(g.edge_index[1, e])
            adj.setdefault(a, []).append((b, e))
            adj.setdefault(b, []).append((a, e))
        parent_of: dict[int, tuple[int, int]] = {}      # bus -> (parent bus, edge)
        children: dict[int, list[int]] = {i: [] for i in range(n)}
        order = [slack]
        visited = [False] * n
        visited[slack] = True
        qi = 0
        while qi < len(order):
            u = order[qi]; qi += 1
            for (w, e) in adj.get(u, []):
                if not visited[w]:
                    visited[w] = True
                    parent_of[w] = (u, e)
                    children[u].append(w)
                    order.append(w)

        # ---- per-unit data
        z = g.edge_feats[:, 0] + 1j * g.edge_feats[:, 1]           # r + jx
        r = g.edge_feats[:, 0]
        S_load = g.node_feats[:, 1] + 1j * g.node_feats[:, 2]      # Pd + jQd

        parent_edge = np.full(n, -1, dtype=int)
        for w, (_, e) in parent_of.items():
            parent_edge[w] = e

        # ---- sweeps (ALG 4). S_flow[e] is the SENDING-end power of edge e
        # (parent -> child), I_edge[e] its current. The current uses the
        # sending-end power and the sending-end voltage, which is the
        # branch equation V[to] = V[from] - z * conj(S_flow / V[from]).
        # |I|^2 in the flow update is lagged by one sweep (fixed point at
        # convergence). Divergence is detected explicitly after each sweep.
        V = np.ones(n, dtype=complex)                  # flat start (ALG 4 step 4)
        S_out = S_load.copy()                          # load + downstream flow
        S_flow = np.zeros(g.n_edges, dtype=complex)
        I_edge = np.zeros(g.n_edges, dtype=complex)
        sweeps, converged = 0, False

        with np.errstate(all="ignore"):
            for sweep in range(1, self.max_sweeps + 1):
                sweeps = sweep
                V_prev = V.copy()
                S_flow_prev = S_flow.copy()

                # BACKWARD: leaves -> root (ALG 4 steps 7-9)
                for u in reversed(order):
                    acc = S_load[u]
                    for w in children[u]:
                        acc = acc + S_flow[parent_of[w][1]]
                    S_out[u] = acc
                    if u != slack:
                        e = parent_edge[u]
                        S_flow[e] = S_out[u] + z[e] * abs(I_edge[e]) ** 2

                # FORWARD: root -> leaves (ALG 4 steps 11-13)
                for u in order:
                    for w in children[u]:
                        e = parent_of[w][1]
                        I_edge[e] = (np.conj(S_flow[e] / V[u])
                                     if V[u] != 0 else 0j)
                        V[w] = V[u] - z[e] * I_edge[e]

                dV = np.max(np.abs(V - V_prev))
                dS = np.max(np.abs(S_flow - S_flow_prev))
                if dV < self.tol_v and dS < self.tol_s:
                    converged = True
                    break
                if not np.isfinite(V).all() or not np.isfinite(S_flow).all():
                    return Solution(converged=False, valid=True,
                                    reason="power flow diverged")

        if not converged:
            return Solution(converged=False, valid=True,
                            reason=f"no convergence in {self.max_sweeps} sweeps")

        # ---- branch results and losses on the converged state (ALG 4 step 15)
        P_loss_pu = 0.0
        for w in order[1:]:
            u = parent_of[w][0]
            e = parent_edge[w]
            I_edge[e] = np.conj(S_flow[e] / V[u]) if V[u] != 0 else 0j
            S_flow[e] = S_out[w] + z[e] * abs(I_edge[e]) ** 2
            P_loss_pu += r[e] * abs(I_edge[e]) ** 2

        slack_pos = slack
        mags = np.abs(V)
        non_slack = np.delete(mags, slack_pos)
        sol = Solution(
            V=V, S_flow=S_flow,
            P_loss_kw=P_loss_pu * g.meta.base_mva * 1000.0,
            v_min=float(non_slack.min()), v_max=float(non_slack.max()),
            converged=converged, sweeps=sweeps, valid=True, reason="ok",
            tol_v=self.tol_v, tol_s=self.tol_s, solver=SOLVER_VERSION,
        )
        sol.band_fraction = sol.band_fraction_in(g.meta.v_band, exclude_slack=slack_pos)
        return sol
