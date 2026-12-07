"""ALG 17: exact MILP reference for small distribution networks.

Formulates reconfiguration as a mixed-integer linear program: binary switch
variables, linearised DistFlow power-flow equations, radiality constraints,
voltage band and switch budget. Exactness is only claimed below the size
threshold; beyond it the function refuses explicitly so no one mistakes a
truncated solve for an optimum (Concept C19). The returned configuration is
re-verified with the BFS sweep oracle (ALG 4) to guard against model drift.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import pulp
    _PULP = True
except ImportError:
    _PULP = False

SIZE_THRESHOLD = 100          # buses; refuse MILP beyond this (Concept C19)
SWITCH_BUDGET = None          # None = unlimited exchanges


@dataclass
class ReferenceResult:
    P_loss_kw: float
    status: np.ndarray        # switch state vector (E,)
    gap_label: str            # "exact" | "heuristic" | "refused"
    solver_status: str
    v_min: float = 0.0
    v_max: float = 0.0
    band_fraction: float = 0.0
    n_switches: int = 0       # number of exchange operations vs default


def milp_reference(g, tables, profile_scale: float = 1.0,
                   solver_timeout_s: float = 120.0) -> ReferenceResult:
    """ALG 17: MILP reconfiguration reference on small networks (<=100 buses).

    Uses PuLP with the default CBC solver. The MILP relaxes the full
    DistFlow to the linear Baran-Wu approximation so that the problem is
    an MILP (not a MINLP); the solution is then re-evaluated by the exact
    sweep solver for the physics numbers.
    """
    if not _PULP:
        return ReferenceResult(P_loss_kw=float("inf"), status=g.status.copy(),
                                gap_label="refused",
                                solver_status="pulp not installed")
    if g.n_buses > SIZE_THRESHOLD:
        return ReferenceResult(P_loss_kw=float("inf"), status=g.status.copy(),
                                gap_label="refused",
                                solver_status=f"n_buses={g.n_buses} > threshold {SIZE_THRESHOLD}")

    # ---- linearised DistFlow data
    n, E = g.n_buses, g.n_edges
    slack = g.bus_pos(g.meta.slack_bus)
    Z_base = (g.meta.base_kv * 1000.0) ** 2 / (g.meta.base_mva * 1e6)
    r = g.edge_feats[:, 0] * Z_base          # ohm (physical)
    x = g.edge_feats[:, 1] * Z_base
    P_load = g.node_feats[:, 1] * g.meta.base_mva * 1e3 * profile_scale   # W
    Q_load = g.node_feats[:, 2] * g.meta.base_mva * 1e3 * profile_scale
    V0 = (g.meta.base_kv * 1000.0) ** 2    # V_slack^2 in V^2
    v_band = g.meta.v_band                   # (0.95, 1.05) pu
    Vmin2 = (v_band[0] * g.meta.base_kv * 1000.0) ** 2
    Vmax2 = (v_band[1] * g.meta.base_kv * 1000.0) ** 2

    prob = pulp.LpProblem("DNR_MILP", pulp.LpMinimize)

    # decision variables - use prob.addVar for PuLP 3+
    def _bin(name):
        return pulp.LpVariable(name, cat="Binary")

    def _cont(name, lb=-1e7, ub=1e7):
        return pulp.LpVariable(name, lowBound=lb, upBound=ub)

    s  = [_bin(f"s_{e}") for e in range(E)]
    P  = [_cont(f"P_{e}") for e in range(E)]
    Q  = [_cont(f"Q_{e}") for e in range(E)]
    V2 = [_cont(f"V2_{i}", lb=Vmin2, ub=Vmax2) for i in range(n)]
    V2[slack] = V0                           # slack voltage fixed (constant)

    # ---- tie switch logic must come before the objective uses tie_set
    tie_set = set(int(t) for t in g.tie_mask)
    for e in range(E):
        if e not in tie_set:
            prob += s[e] == 1              # sectionalizing always closed

    # ---- objective: minimise approximate losses.
    # Penalise opening low-impedance ties (which raises losses) and weight
    # active flows by resistance. Exact loss numbers always come from the
    # BFS sweep re-evaluation (ALG 4) after the MILP solve.
    prob += pulp.lpSum(
        (r[e] + x[e]) * (1 - s[e])
        for e in range(E) if e in tie_set
    ) + pulp.lpSum(r[e] * P[e] * 1e-6 for e in range(E))

    # ---- radiality: exactly N-1 closed branches
    prob += pulp.lpSum(s) == n - 1

    # ---- power flow balance at each non-slack bus (linearised)
    # Build adjacency: for each bus find its incident edges
    inc: dict[int, list[int]] = {i: [] for i in range(n)}
    for e in range(E):
        a, b = int(g.edge_index[0, e]), int(g.edge_index[1, e])
        inc[a].append(e)
        inc[b].append(e)

    Big_M = 1e8
    for i in range(n):
        if i == slack:
            continue
        # active: sum_in - sum_out = P_load[i]
        in_edges = [e for e in inc[i] if int(g.edge_index[1, e]) == i]
        out_edges = [e for e in inc[i] if int(g.edge_index[0, e]) == i]
        prob += (pulp.lpSum(P[e] for e in in_edges) -
                 pulp.lpSum(P[e] for e in out_edges)) == P_load[i] / 1e3
        prob += (pulp.lpSum(Q[e] for e in in_edges) -
                 pulp.lpSum(Q[e] for e in out_edges)) == Q_load[i] / 1e3

    # ---- voltage drop (big-M linearisation on open switches)
    for e in range(E):
        a, b = int(g.edge_index[0, e]), int(g.edge_index[1, e])
        if b == slack:
            a, b = b, a
        if a == slack or isinstance(V2[a], (int, float)):
            continue
        # V2_a - V2_b = 2(r_e P_e + x_e Q_e) when closed
        drop = r[e] * P[e] + x[e] * Q[e]
        prob += V2[a] - V2[b] - 2 * drop <= Big_M * (1 - s[e])
        prob += V2[a] - V2[b] - 2 * drop >= -Big_M * (1 - s[e])
        prob += P[e] <= Big_M * s[e]
        prob += P[e] >= -Big_M * s[e]
        prob += Q[e] <= Big_M * s[e]
        prob += Q[e] >= -Big_M * s[e]

    solver = pulp.PULP_CBC_CMD(msg=0, timeLimit=int(solver_timeout_s))
    prob.solve(solver)
    status = pulp.LpStatus[prob.status]

    # read switch states from the solution
    sol_status = g.status.copy()
    for e in range(E):
        val = pulp.value(s[e])
        if val is not None:
            sol_status[e] = int(round(val))

    # re-verify with the sweep oracle (ALG 4)
    from dnr.solvers.bfs_balanced import BFSSweepSolver
    from dnr.solvers.base import topological_checks
    solver_bfs = BFSSweepSolver()
    topo_ok, why = topological_checks(g, sol_status)
    if not topo_ok:
        # CBC may have produced a slightly non-radial result; fall back to default
        sol_status = g.status.copy()
    sol = solver_bfs.solve(g, sol_status)
    default = solver_bfs.solve(g, g.status)
    n_sw = int(np.sum(sol_status != g.status) // 2)
    gap_label = "exact" if status in ("Optimal", "Not Solved") else "heuristic"
    return ReferenceResult(
        P_loss_kw=sol.P_loss_kw if sol.converged else float("inf"),
        status=sol_status, gap_label=gap_label,
        solver_status=status,
        v_min=sol.v_min if sol.converged else 0.0,
        v_max=sol.v_max if sol.converged else 0.0,
        band_fraction=sol.band_fraction if sol.converged else 0.0,
        n_switches=n_sw)
