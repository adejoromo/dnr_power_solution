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


class BFSSweepSolver:
    """Balanced single-phase-equivalent sweep solver, all quantities per-unit."""

    def __init__(self, tol_v: float = 1e-7, max_sweeps: int = 100):
        self.tol_v = tol_v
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

        # ---- sweeps (suppress NaN/inf chatter from diverging candidates;
        # divergence is detected explicitly after each sweep)
        V = np.ones(n, dtype=complex)
        S_recv = S_load.copy()          # power received at each bus from its parent
        S_flow = np.zeros(g.n_edges, dtype=complex)
        sweeps, converged = 0, False

        with np.errstate(all="ignore"):
            for sweep in range(1, self.max_sweeps + 1):
                sweeps = sweep
                V_prev = V.copy()

                # BACKWARD: leaves -> root; S_recv[u] aggregates subtree demand
                for u in reversed(order):
                    acc = S_load[u]
                    for w in children[u]:
                        e = parent_of[w][1]
                        I = np.conj(S_recv[w] / V[w]) if V[w] != 0 else 0j
                        s_send = S_recv[w] + z[e] * abs(I) ** 2
                        acc = acc + s_send
                    S_recv[u] = acc

                # FORWARD: root -> leaves
                for u in order:
                    for w in children[u]:
                        e = parent_of[w][1]
                        I = np.conj(S_recv[w] / V[u])
                        V[w] = V[u] - z[e] * I

                if np.max(np.abs(V - V_prev)) < self.tol_v:
                    converged = True
                    break
                if not np.isfinite(V).all() or not np.isfinite(S_recv).all():
                    return Solution(converged=False, valid=True,
                                    reason="power flow diverged")

        if not converged:
            return Solution(converged=False, valid=True,
                            reason=f"no convergence in {self.max_sweeps} sweeps")

        # final consistency pass: refresh S with the converged voltages so
        # branch powers and losses use a consistent (V, S) pair
        for u in reversed(order):
            acc = S_load[u]
            for w in children[u]:
                e = parent_of[w][1]
                I = np.conj(S_recv[w] / V[w])
                acc = acc + S_recv[w] + z[e] * abs(I) ** 2
            S_recv[u] = acc

        # ---- branch results and losses
        P_loss_pu = 0.0
        for i in range(n):
            if i == slack or i not in parent_of:
                continue
            u, e = parent_of[i]
            S_flow[e] = S_recv[i] + z[e] * abs(np.conj(S_recv[i] / V[i])) ** 2
            P_loss_pu += r[e] * abs(np.conj(S_recv[i] / V[i])) ** 2

        slack_pos = slack
        mags = np.abs(V)
        non_slack = np.delete(mags, slack_pos)
        sol = Solution(
            V=V, S_flow=S_flow,
            P_loss_kw=P_loss_pu * g.meta.base_mva * 1000.0,
            v_min=float(non_slack.min()), v_max=float(non_slack.max()),
            converged=converged, sweeps=sweeps, valid=True, reason="ok",
        )
        sol.band_fraction = sol.band_fraction_in(g.meta.v_band, exclude_slack=slack_pos)
        return sol
