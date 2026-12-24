"""Complete enumeration of radial configurations: the exact loss optimum.

A radial configuration of a feeder with N buses and E branches has exactly
N-1 closed branches, so it has K = E - (N-1) open ones (K = number of
fundamental loops = number of ties). The search space is therefore all
K-subsets of branches to open. Each subset is checked for radiality with a
union-find pass (cheap); only radial subsets are solved with the power-flow
oracle, and the lowest-loss radial configuration is returned.

Because every radial configuration is considered, the result is the exact
minimum of loss over radial configurations, provided the enumeration is
complete (no subset skipped). It is only attempted when the number of subsets
is within a limit; larger feeders get the iterated-local-search reference.

Voltage band is not part of the objective here; the band fraction and minimum
voltage of the optimum are reported alongside it.
"""
from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np

from dnr.audit.milp_ref import ReferenceResult
from dnr.solvers.bfs_balanced import BFSSweepSolver


def enumerate_radial_optimum(g, max_combinations: int = 2_000_000) -> ReferenceResult | None:
    """Exact minimum-loss radial configuration by complete enumeration.

    Returns None when the number of candidate subsets exceeds max_combinations
    (the caller should then use a heuristic).
    """
    E, N = g.n_edges, g.n_buses
    K = E - (N - 1)
    if K < 0:
        raise ValueError("network has fewer branches than a spanning tree")
    n_subsets = comb(E, K)
    if n_subsets > max_combinations:
        return None

    ea = [int(x) for x in g.edge_index[0, :E]]
    eb = [int(x) for x in g.edge_index[1, :E]]
    solver = BFSSweepSolver()
    best_loss = float("inf")
    best_status = None
    best_sol = None
    n_radial = 0
    n_converged = 0

    for opened in combinations(range(E), K):
        open_set = set(opened)
        parent = list(range(N))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        radial = True
        for e in range(E):
            if e in open_set:
                continue
            ra, rb = find(ea[e]), find(eb[e])
            if ra == rb:                  # closed loop: not radial
                radial = False
                break
            parent[ra] = rb
        if not radial:
            continue
        n_radial += 1

        status = np.ones(E, dtype=float)
        status[list(opened)] = 0.0
        sol = solver.solve(g, status)
        if not sol.converged:
            continue
        n_converged += 1
        if sol.P_loss_kw < best_loss - 1e-9:
            best_loss = sol.P_loss_kw
            best_status = status.copy()
            best_sol = sol

    if best_status is None:
        raise RuntimeError("no radial configuration converged")

    n_sw = int(np.sum(best_status != g.status) // 2)
    return ReferenceResult(
        P_loss_kw=best_loss,
        status=best_status,
        gap_label="exact",
        solver_status=(f"complete enumeration: {n_subsets} subsets, "
                       f"{n_radial} radial, {n_converged} converged"),
        v_min=best_sol.v_min,
        v_max=best_sol.v_max,
        band_fraction=best_sol.band_fraction,
        n_switches=n_sw)
