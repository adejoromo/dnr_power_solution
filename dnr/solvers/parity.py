"""ALG 6: backend parity gate.

Compares two backends on frozen scenarios: identical switch states,
identical metrics, explicit tolerances per metric. The gate is a CI stage:
training and deployment are blocked while it fails, converting solver drift
from a silent production bug into a loud build failure (Concept C22).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .base import Solution

# metric -> tolerance (explicit, per ALG 6: sweep oracle vs NR backend)
TOLERANCES = {
    "P_loss_kw": 0.5,         # 0.25 % of the ~200 kW base loss
    "v_min": 0.002,
    "v_max": 0.002,
    "V_profile": 0.005,       # max |dV| over buses, pu
    "band_fraction": 0.05,
}


@dataclass
class ParityReport:
    gate: bool = True
    failures: list = field(default_factory=list)

    def add(self, scenario: str, metric: str, a, b, tol):
        self.gate = False
        self.failures.append(
            f"{scenario}: {metric} differs: {a:.6g} vs {b:.6g} "
            f"(tol {tol}, |d| {abs(a - b):.6g})")


def _metric(sol: Solution, name: str, slack: int):
    if name == "V_profile":
        mags = np.abs(sol.V)
        return np.delete(mags, slack)
    return getattr(sol, name)


def parity_check(backend_a, backend_b, scenarios, tolerances=None) -> ParityReport:
    """scenarios: list of (name, graph, switch_states, kwargs_for_b)."""
    tol = tolerances or TOLERANCES
    rep = ParityReport()
    for (name, g, states, kw) in scenarios:
        a = backend_a.solve(g, states)
        b = backend_b.solve(g, states, **kw)
        if a.valid != b.valid:
            rep.add(name, "valid", int(a.valid), int(b.valid), 0)
            continue
        if not a.valid:
            continue
        slack = g.bus_pos(g.meta.slack_bus)
        for m, t in tol.items():
            va, vb = _metric(a, m, slack), _metric(b, m, slack)
            if m == "V_profile":
                d = float(np.max(np.abs(va - vb)))
                if d > t:
                    rep.add(name, m, d, 0.0, t)
            elif isinstance(va, float):
                if abs(va - vb) > t:
                    rep.add(name, m, va, vb, t)
        if not (a.converged and b.converged):
            rep.add(name, "converged", int(a.converged), int(b.converged), 0)
    return rep


class ParityError(RuntimeError):
    """The parity gate failed (or was required and could not run)."""


def run_parity_gate(tables, g, mode: str = "if_available") -> dict:
    """ALG 6 as a gate a run must pass before it trains.

    Compares the sweep oracle with the independent Newton-Raphson backend on
    the base state and on one reconfigured state. Returns a record for the run
    manifest. ``mode``:
      require       the gate must run and pass; a missing backend is an error
      if_available  run it when pandapower is installed, record 'skipped' if not
      skip          do not run it (recorded as skipped, never as passed)
    A failing comparison always raises: solver drift must stop the run.
    """
    if mode not in ("require", "if_available", "skip"):
        raise ValueError(f"parity mode must be require|if_available|skip, got {mode!r}")
    if mode == "skip":
        return {"status": "skipped", "reason": "mode=skip", "failures": []}
    try:
        from .pandapower_backend import PandapowerBackend
    except ImportError as e:
        if mode == "require":
            raise ParityError(f"parity gate required but no second backend: {e}") from e
        return {"status": "skipped", "reason": f"no second backend ({e})",
                "failures": []}

    import numpy as np
    from .base import feasible_pairs
    from .bfs_balanced import BFSSweepSolver

    scenarios = [("base", g, None, {"tables": tables})]
    pairs = feasible_pairs(g, g.status)
    if pairs:
        t, o = pairs[0]
        s = np.asarray(g.status, dtype=int).copy()
        s[t], s[o] = 1, 0
        scenarios.append(("one_exchange", g, s, {"tables": tables}))
    rep = parity_check(BFSSweepSolver(), PandapowerBackend(), scenarios)
    if not rep.gate:
        raise ParityError("backend parity failed: " + "; ".join(rep.failures))
    return {"status": "passed", "reason": "", "failures": [],
            "scenarios": [n for n, *_ in scenarios], "tolerances": dict(TOLERANCES)}
