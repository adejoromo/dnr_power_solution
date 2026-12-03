"""pandapower backend: independent steady-state solver and parity target (ALG 6).

Builds a pandapower net from the canonical NetworkTables, runs runpp
(Newton-Raphson, a genuinely independent method from the sweep), and maps
the result into the shared Solution record. The parity gate (ALG 6) compares
this against the BFS sweep oracle on frozen scenarios: two independent
backends must agree before any training is allowed (Concept C22).
"""
from __future__ import annotations

import numpy as np
import pandapower as pp

from dnr.report.profiler import COUNTERS

from .base import Solution, topological_checks


class PandapowerBackend:
    """Solves the balanced equivalent via pandapower NR. Needs the tables."""

    def __init__(self, enforce_q_lims: bool = False):
        self.enforce_q_lims = enforce_q_lims

    def solve(self, g, switch_states=None, tables=None) -> Solution:
        COUNTERS.solver_calls += 1
        status = np.asarray(
            g.status if switch_states is None else switch_states, dtype=int)
        valid, reason = topological_checks(g, status)
        if not valid:
            return Solution(converged=False, valid=False, reason=reason)
        if tables is None:
            raise ValueError("PandapowerBackend.solve requires tables=NetworkTables")

        net = pp.create_empty_network(sn_mva=g.meta.base_mva, f_hz=50.0)
        pos: dict[int, int] = {}
        for _, row in tables.bus.iterrows():
            pos[int(row["bus_id"])] = pp.create_bus(
                net, vn_kv=g.meta.base_kv, name=str(int(row["bus_id"])))

        pp.create_ext_grid(net, bus=pos[g.meta.slack_bus], vm_pu=1.0)

        for _, row in tables.bus.iterrows():
            if row["pd_kw"] or row["qd_kvar"]:
                pp.create_load(net, bus=pos[int(row["bus_id"])],
                               p_mw=float(row["pd_kw"]) / 1000.0,
                               q_mvar=float(row["qd_kvar"]) / 1000.0)

        for i, row in enumerate(tables.branch.iterrows()):
            br = row[1]
            if status[i] != 1:
                continue
            # total branch ohms; length 1 km -> per-km values equal totals
            pp.create_line_from_parameters(
                net, from_bus=pos[int(br["from_bus"])],
                to_bus=pos[int(br["to_bus"])],
                length_km=1.0,
                r_ohm_per_km=float(br["r_ohm"]),
                x_ohm_per_km=float(br["x_ohm"]),
                c_nf_per_km=0.0, max_i_ka=100.0)

        pp.runpp(net, init="flat", enforce_q_lims=self.enforce_q_lims)

        # map results: pandapower buses were created in tables.bus order
        bus_order = list(tables.bus["bus_id"].astype(int))
        V = np.ones(g.n_buses, dtype=complex)
        for k, bid in enumerate(bus_order):
            V[g.bus_pos(bid)] = net.res_bus.vm_pu.iloc[k]

        total_loss_kw = float(net.res_line.pl_mw.sum()) * 1000.0
        slack = g.bus_pos(g.meta.slack_bus)
        mags = np.abs(V)
        non_slack = np.delete(mags, slack)
        sol = Solution(
            V=V, S_flow=None,
            P_loss_kw=total_loss_kw,
            v_min=float(non_slack.min()), v_max=float(non_slack.max()),
            converged=bool(net.converged), valid=True, reason="pandapower",
        )
        sol.band_fraction = sol.band_fraction_in(g.meta.v_band, exclude_slack=slack)
        return sol
