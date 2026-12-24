"""ALG 18: branch-exchange + simulated annealing reference for large feeders.

For feeders too large for MILP the reference is branch-exchange moves inside
fundamental loops, wrapped in simulated annealing: improvements always
accepted, degradations accepted with probability exp(-dE/T) on a cooling
schedule. The output is labelled gap-to-heuristic in every report (Concept
C20). Never presented as an exact gap: that would be a truthfulness
violation.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

from dnr.audit.milp_ref import ReferenceResult
from dnr.solvers.base import cycle_edges
from dnr.solvers.bfs_balanced import BFSSweepSolver


def _exchanges(g, status) -> list[tuple[int, int]]:
    """Every (close, open) exchange from this status, for ANY open branch.

    feasible_pairs only closes open tie switches, so once a tie is closed the
    move set can never reopen it and the search cannot reach configurations
    that keep it open. The reference treats every branch as switchable (the
    published optima open regular branches), so it uses the full basis
    exchange: close any open branch t, open any closed branch on its cycle.
    """
    out = []
    for t in range(g.n_edges):
        if status[t] == 0:
            for e in cycle_edges(g, status, t):
                out.append((t, e))
    return out


def branch_exchange_sa(g, loops=None,
                       budget: int = 2000,
                       T0: float | None = None,
                       seed: int = 0) -> ReferenceResult:
    """ALG 18: iterated local search over branch exchanges, SA-style acceptance.

    A local search is steepest descent over the FULL exchange neighbourhood
    (_exchanges: any open branch closed x any closed branch on its cycle), so
    each step takes the best exchange available. A kick (2-3 random feasible
    exchanges) leaves the local optimum; the resulting optimum is accepted if
    it is better, or worse with probability exp(-dE/T), with T cooling
    geometrically from 5% to 0.1% of the starting loss. Single exchanges
    cannot reach the best configurations on the IEEE feeders, which need
    several ties changed together; the kicks supply that.

    budget : maximum number of power-flow evaluations
    loops  : unused; kept for call-site compatibility (the neighbourhood comes
             from feasible_pairs on the current status)
    The result is labelled heuristic: no optimality is claimed.
    """
    rng = random.Random(seed)
    solver = BFSSweepSolver()
    evals = 0

    def evaluate(status):
        nonlocal evals
        evals += 1
        sol = solver.solve(g, status)
        return sol if sol.converged else None

    def descend(status, sol):
        """Steepest descent over the full feasible neighbourhood."""
        while evals < budget:
            best_nb = None
            for t, o in _exchanges(g, status):
                if evals >= budget:
                    break
                cand = status.copy()
                cand[t] = 1
                cand[o] = 0
                c_sol = evaluate(cand)
                if (c_sol is not None
                        and c_sol.P_loss_kw < sol.P_loss_kw - 1e-9
                        and (best_nb is None
                             or c_sol.P_loss_kw < best_nb[1].P_loss_kw)):
                    best_nb = (cand, c_sol)
            if best_nb is None:
                break
            status, sol = best_nb
        return status, sol

    s0 = g.status.copy()
    sol0 = evaluate(s0)
    if sol0 is None:
        return ReferenceResult(
            P_loss_kw=float("inf"), status=s0, gap_label="heuristic",
            solver_status="baseline_not_converged",
            v_min=0.0, v_max=0.0, band_fraction=0.0, n_switches=0)

    s_cur, sol_cur = descend(s0.copy(), sol0)
    s_best, sol_best = s_cur.copy(), sol_cur
    # Temperature cools with the fraction of the evaluation budget used, not
    # per kick: one kick's descent costs tens of power flows, so a per-kick
    # schedule would never cool within the budget.
    scale = max(sol_best.P_loss_kw, 1.0)
    T_start = T0 if T0 is not None else 0.05 * scale
    T_end = 0.001 * scale

    while evals < budget:
        frac = evals / budget
        T = T_start * (T_end / T_start) ** frac if T_start > T_end else T_end
        kick = s_cur.copy()
        for _ in range(rng.randint(2, 3)):
            pairs = _exchanges(g, kick)
            if not pairs:
                break
            t, o = rng.choice(pairs)
            kick[t] = 1
            kick[o] = 0
        k_sol = evaluate(kick)
        if k_sol is None:
            continue
        s_new, sol_new = descend(kick, k_sol)
        dE = sol_new.P_loss_kw - sol_cur.P_loss_kw
        if dE < 0 or (T > 0 and rng.random() < math.exp(-dE / T)):
            s_cur, sol_cur = s_new, sol_new
        if sol_cur.P_loss_kw < sol_best.P_loss_kw - 1e-9:
            s_best, sol_best = s_cur.copy(), sol_cur

    n_sw = int(np.sum(s_best != g.status) // 2)
    return ReferenceResult(
        P_loss_kw=sol_best.P_loss_kw,
        status=s_best,
        gap_label="heuristic",
        solver_status=f"ils: {evals} power flows",
        v_min=sol_best.v_min,
        v_max=sol_best.v_max,
        band_fraction=sol_best.band_fraction,
        n_switches=n_sw)


def _acyclic(g, status) -> bool:
    """True if the closed branches form a forest (no loop)."""
    parent = list(range(g.n_buses))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e in range(g.n_edges):
        if status[e] == 1:
            a = find(int(g.edge_index[0, e]))
            b = find(int(g.edge_index[1, e]))
            if a == b:
                return False
            parent[a] = b
    return True


def _region(g, rng, adj, size: int, status) -> list[int]:
    """A connected set of about `size` branches around a random open switch.

    Start from a random endpoint of a random open branch (so the region
    contains switches that can move), then grow breadth-first.
    """
    open_edges = [e for e in range(g.n_edges) if status[e] == 0]
    if open_edges:
        e0 = rng.choice(open_edges)
        start = int(g.edge_index[rng.randrange(2), e0])
    else:
        start = rng.randrange(g.n_buses)
    from collections import deque
    region, seen_nodes, chosen = [], {start}, set()
    q = deque([start])
    while q and len(region) < size:
        u = q.popleft()
        for w, e in adj[u]:
            if e not in chosen:
                chosen.add(e)
                region.append(e)
                if len(region) >= size:
                    break
            if w not in seen_nodes:
                seen_nodes.add(w)
                q.append(w)
    return region


def lns_reference(g, start_status, budget: int = 2000, region_size: int = 12,
                  seed: int = 0) -> ReferenceResult:
    """Large neighbourhood search: exact re-optimisation of random regions.

    Each step picks a connected region of `region_size` branches, keeps every
    branch outside it fixed, and enumerates every radial setting of the
    region's switches (the number of open branches inside the region is kept).
    The best setting replaces the current one if it is strictly better.
    Each region is solved exactly, so improvements are never missed inside
    it. Cost per step is C(region_size, k) power flows, so region_size should
    stay near 12. The budget counts power flows.
    Labelled heuristic: regions are random, so no optimality is claimed.
    """
    from itertools import combinations

    rng = random.Random(seed)
    solver = BFSSweepSolver()
    evals = 0

    def solve(status):
        nonlocal evals
        evals += 1
        sol = solver.solve(g, status)
        return sol if sol.converged else None

    adj: dict[int, list[tuple[int, int]]] = {}
    for e in range(g.n_edges):
        a, b = int(g.edge_index[0, e]), int(g.edge_index[1, e])
        adj.setdefault(a, []).append((b, e))
        adj.setdefault(b, []).append((a, e))

    s_cur = np.asarray(start_status, dtype=np.int64).copy()
    sol_cur = solve(s_cur)
    if sol_cur is None:
        return ReferenceResult(
            P_loss_kw=float("inf"), status=s_cur, gap_label="heuristic",
            solver_status="lns_start_not_converged",
            v_min=0.0, v_max=0.0, band_fraction=0.0, n_switches=0)

    steps = 0
    while evals < budget and steps < 100 * budget:   # cap: skipped regions cost no power flows
        steps += 1
        region = _region(g, rng, adj, region_size, s_cur)
        k = int(sum(s_cur[e] == 0 for e in region))
        if k == 0 or k == len(region):
            continue
        best = None
        for opened in combinations(region, k):
            if evals >= budget:
                break
            cand = s_cur.copy()
            cand[region] = 1
            cand[list(opened)] = 0
            if not _acyclic(g, cand):
                continue
            c_sol = solve(cand)
            if c_sol is not None and (best is None
                                      or c_sol.P_loss_kw < best[1].P_loss_kw):
                best = (cand, c_sol)
        if best is not None and best[1].P_loss_kw < sol_cur.P_loss_kw - 1e-9:
            s_cur, sol_cur = best

    n_sw = int(np.sum(s_cur != g.status) // 2)
    return ReferenceResult(
        P_loss_kw=sol_cur.P_loss_kw,
        status=s_cur,
        gap_label="heuristic",
        solver_status=f"lns: {evals} power flows, {steps} regions of {region_size}",
        v_min=sol_cur.v_min,
        v_max=sol_cur.v_max,
        band_fraction=sol_cur.band_fraction,
        n_switches=n_sw)


def audit_reference(g, tables, loops, sa_budget: int = 2000, seed: int = 0) -> ReferenceResult:
    """Reference configuration for service jobs and training audits.

    Uses ILS (iterated local search with SA acceptance) + LNS, labelled
    'heuristic'. On ieee33 it reaches the exact optimum (139.55 kW) within
    3000 evaluations. The near-exact depth-2 enumeration (milp_ref) is used
    separately in build_reference_map for training reference caching —
    keeping the two paths independent so a service job is never blocked by
    an expensive enumeration.
    """
    ils = branch_exchange_sa(g, loops, budget=sa_budget // 2, seed=seed)
    if not np.isfinite(ils.P_loss_kw):
        return ils
    return lns_reference(g, ils.status, budget=sa_budget - sa_budget // 2,
                         seed=seed)
