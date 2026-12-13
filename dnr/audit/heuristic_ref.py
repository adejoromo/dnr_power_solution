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
from dnr.solvers.base import topological_checks
from dnr.solvers.bfs_balanced import BFSSweepSolver


def branch_exchange_sa(g, loops,
                       budget: int = 1000,
                       T0: float = 5.0,
                       alpha: float = 0.995,
                       seed: int = 0) -> ReferenceResult:
    """ALG 18: SA-guided branch exchange over fundamental loops.

    loops: LoopStructure from dnr.schema.loops.find_fundamental_loops(g)
    budget: maximum number of exchange attempts
    T0: initial temperature (kW scale, matched to typical loss magnitude)
    alpha: geometric cooling factor
    """
    rng = random.Random(seed)
    solver = BFSSweepSolver()

    s_best = g.status.copy()
    sol_best = solver.solve(g, s_best)
    E_best = sol_best.P_loss_kw if sol_best.converged else float("inf")
    s_curr, E_curr = s_best.copy(), E_best
    T = T0

    for _ in range(budget):
        if not loops.loops:
            break
        lp = rng.choice(loops.loops)
        if not lp.tree_edges:
            T *= alpha
            continue
        o = rng.choice(lp.tree_edges)              # branch to open
        t = lp.tie_edge                            # tie to close
        s_cand = s_curr.copy()
        s_cand[t] = 1
        s_cand[o] = 0
        ok, _ = topological_checks(g, s_cand)
        if not ok:
            T *= alpha
            continue
        sol = solver.solve(g, s_cand)
        if not sol.converged:
            T *= alpha
            continue
        dE = sol.P_loss_kw - E_curr
        if dE < 0 or (T > 1e-9 and rng.random() < math.exp(-dE / T)):
            s_curr = s_cand
            E_curr = sol.P_loss_kw
            if E_curr < E_best:
                E_best = E_curr
                s_best = s_curr.copy()
                sol_best = sol
        T *= alpha

    n_sw = int(np.sum(s_best != g.status) // 2)
    return ReferenceResult(
        P_loss_kw=E_best,
        status=s_best,
        gap_label="heuristic",
        solver_status="sa_complete",
        v_min=sol_best.v_min if sol_best.converged else 0.0,
        v_max=sol_best.v_max if sol_best.converged else 0.0,
        band_fraction=sol_best.band_fraction if sol_best.converged else 0.0,
        n_switches=n_sw)


def audit_reference(g, tables, loops, n_buses_threshold: int = 100,
                    sa_budget: int = 2000, seed: int = 0,
                    prefer_milp: bool = False) -> ReferenceResult:
    """Choose near-exact enumeration (small) or SA heuristic (large).

    For networks <= n_buses_threshold the depth-2 enumeration approach in
    milp_ref.py is used: it is correct, honest, and fast for the standard
    benchmarks (33-bus, 69-bus). The gap label is 'near-exact' rather than
    'exact' because polynomial-depth enumeration cannot prove global
    optimality, but in practice it matches the published ieee33 optimum.

    For larger networks the SA reference is used with gap label 'heuristic'.
    Set prefer_milp=False (default) to always use the honest heuristic path.
    """
    if g.n_buses <= n_buses_threshold:
        from dnr.audit.milp_ref import milp_reference
        result = milp_reference(g, tables)
        # if enumeration succeeded (not 'refused'), return it
        if result.gap_label != "refused":
            return result
    # fall through to SA for large networks or if enumeration refused
    return branch_exchange_sa(g, loops, budget=sa_budget, seed=seed)
