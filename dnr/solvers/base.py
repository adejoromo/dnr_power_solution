"""SolverBackend protocol, Solution record and structural checks (ALG 4-5).

The solver layer turns a switch configuration into physics: voltages,
flows, losses and constraint status. Three backends implement one protocol
(balanced sweep, pandapower, OpenDSS). ALG 5 defines the structural checks
every backend shares: radiality via union-find, island-freedom, O(E*alpha(N)).
An invalid configuration can never enter a power flow (Concept C22).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from dnr.schema.graph import GraphData

V_BAND_KEY = "v_band"


# ---------------------------------------------------------------- helpers
# module-level so the tier ladder / beam search can use them on any state

def cycle_edges(g, status, tie: int) -> list[int]:
    """Closed-graph path (branch indices) between the endpoints of `tie`."""
    from collections import deque
    src, dst = int(g.edge_index[0, tie]), int(g.edge_index[1, tie])
    closed_adj: dict[int, list[tuple[int, int]]] = {}
    for e in range(g.n_edges):
        if status[e] == 1:
            a, b = int(g.edge_index[0, e]), int(g.edge_index[1, e])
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
        return []
    edges, cur = [], dst
    while parent[cur][0] is not None:
        edges.append(parent[cur][1])
        cur = parent[cur][0]
    return edges


def open_branches(g, status) -> list[int]:
    """Every open branch: the K loop-closing candidates of the current state.

    Any branch may be switched, tie or regular, so the open set is not the
    tie list. Its size is always K = E - (N - 1).
    """
    return [t for t in range(g.n_edges) if status[t] == 0]


def feasible_pairs(g, status) -> list[tuple[int, int]]:
    """All (close, open) exchanges valid from this status (C6).

    close: any open branch t; open: any closed branch on t's cycle. Matroid
    basis exchange keeps the result a spanning tree, so every pair is radial.
    """
    actions = []
    for t in open_branches(g, status):
        for e in cycle_edges(g, status, t):
            actions.append((t, e))
    return actions


@dataclass
class Solution:
    """Result of one power-flow solve on one switch configuration."""
    V: np.ndarray = None                # (N,) complex bus voltages, pu
    S_flow: np.ndarray = None           # (E,) complex sending-end power, pu
    P_loss_kw: float = 0.0
    v_min: float = 0.0                  # min |V| over non-slack buses, pu
    v_max: float = 0.0
    band_fraction: float = 0.0          # fraction of buses inside the band
    converged: bool = False
    sweeps: int = 0
    tol_v: float = 0.0                  # voltage tolerance the solve used (pu)
    tol_s: float = 0.0                  # power tolerance the solve used (pu)
    solver: str = ""                    # backend name + version, for provenance
    valid: bool = False                 # structural verdict (ALG 5)
    reason: str = ""

    def band_fraction_in(self, band, exclude_slack: int | None = None) -> float:
        mags = np.abs(self.V)
        if exclude_slack is not None:
            mags = np.delete(mags, exclude_slack)
        return float(np.mean((mags >= band[0]) & (mags <= band[1])))


def topological_checks(g: GraphData, switch_states) -> tuple[bool, str]:
    """ALG 5: radial AND island-free via union-find over closed edges.

    N-1 closed edges AND full connectivity is necessary and sufficient for
    a radial feeder. Islands without the slack are reported as diagnostics.
    """
    n = g.n_buses
    status = np.asarray(
        g.status if switch_states is None else switch_states, dtype=int)
    closed = [i for i in range(g.n_edges) if status[i] == 1]

    parent = list(range(n))
    size = [1] * n                      # union by size + path halving: O(E α(N))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e in closed:
        a, b = int(g.edge_index[0, e]), int(g.edge_index[1, e])
        ra, rb = find(a), find(b)
        if ra != rb:
            if size[ra] < size[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            size[ra] += size[rb]

    root_comp = find(g.bus_pos(g.meta.slack_bus))
    islands = [i for i in range(n) if find(i) != root_comp]
    if islands:
        buses = [int(g.bus_ids[i]) for i in islands]
        return False, f"islands without slack: buses {buses}"
    if len(closed) != n - 1:
        return False, (f"not radial: {len(closed)} closed edges, "
                       f"need N-1 = {n - 1}")
    return True, "radial and island-free"


@runtime_checkable
class SolverBackend(Protocol):
    """One method, three interchangeable implementations (ALG 4-6)."""

    def solve(self, g: GraphData, switch_states=None, **kw) -> Solution:
        ...
