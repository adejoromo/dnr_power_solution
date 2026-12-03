"""Fundamental loops and the coupling mask (ALG 3, Concepts C5-C7).

A spanning tree over the closed branches is grown from the slack by BFS;
each open tie edge plus its tree path is one fundamental loop; two loops are
coupled when they share a closed (tree) branch, because switching both would
open the shared branch twice or close a cycle. K = number of ties.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .graph import GraphData


@dataclass
class Loop:
    tie_edge: int                 # edge index of the (open) tie
    tree_edges: list              # edge indices along the tree path u -> v
    bus_path: list                # bus positions along the path u -> ... -> v

    @property
    def edges(self) -> set:
        return set(self.tree_edges) | {self.tie_edge}


@dataclass
class LoopStructure:
    loops: list                   # [Loop] * K
    coupling_mask: np.ndarray     # (K, K): 1 = incompatible (or self)
    tree_edges: set               # closed branches forming the spanning tree

    @property
    def K(self) -> int:
        return len(self.loops)


def _spanning_tree(g: GraphData):
    """BFS from the slack over closed branches; returns parent arrays."""
    N = g.n_buses
    root = g.bus_pos(g.meta.slack_bus)
    parent_bus = [-1] * N
    parent_edge = [-1] * N
    visited = [False] * N
    visited[root] = True
    # adjacency over closed branches (first half of edge_index = forward refs)
    adj: dict[int, list] = {}
    for i in range(g.n_edges):
        if g.status[i] == 1:
            a, b = int(g.edge_index[0, i]), int(g.edge_index[1, i])
            adj.setdefault(a, []).append((b, i))
            adj.setdefault(b, []).append((a, i))
    tree_edges: list[int] = []
    queue = [root]
    while queue:
        u = queue.pop(0)
        for (w, e) in adj.get(u, []):
            if not visited[w]:
                visited[w] = True
                parent_bus[w] = u
                parent_edge[w] = e
                tree_edges.append(e)
                queue.append(w)
    if not all(visited):
        unreachable = [int(g.bus_ids[i]) for i in range(N) if not visited[i]]
        raise ValueError(f"closed branches do not span all buses: {unreachable}")
    return parent_bus, parent_edge, set(tree_edges), root


def _path_to_root(x: int, parent_bus, parent_edge):
    """Buses [root .. x] and the edges along that path."""
    buses, edges = [], []
    cur = x
    while cur != -1:
        buses.append(cur)
        if parent_bus[cur] != -1:
            edges.append(parent_edge[cur])
        cur = parent_bus[cur]
    buses = buses[::-1]              # root .. x
    edges = edges[::-1]             # edge i connects buses[i] -> buses[i+1]
    return buses, edges


def find_fundamental_loops(g: GraphData) -> LoopStructure:
    """ALG 3: one fundamental loop per open tie, plus the coupling mask."""
    parent_bus, parent_edge, tree_edges, root = _spanning_tree(g)

    loops: list[Loop] = []
    for t in g.tie_mask:
        t = int(t)
        u, v = int(g.edge_index[0, t]), int(g.edge_index[1, t])
        bu, eu = _path_to_root(u, parent_bus, parent_edge)
        bv, ev = _path_to_root(v, parent_bus, parent_edge)
        # longest common prefix (>= root, so c >= 1)
        c = 0
        while c < min(len(bu), len(bv)) and bu[c] == bv[c]:
            c += 1
        if c == 0:
            raise ValueError("tie endpoints share no root path (network not connected)")
        if c == len(bu):
            # u lies on the root->v path (u is an ancestor of v)
            bus_path = bv[c - 1:]
            tree_path = ev[c - 1:]
        elif c == len(bv):
            # v is an ancestor of u
            bus_path = bu[c - 1:][::-1]
            tree_path = eu[c - 1:][::-1]
        else:
            # path: u ... bu[c] (child on u's side), divergence, bv[c] ... v
            bus_path = bu[:c - 1:-1] + [bu[c - 1]] + bv[c:]
            up = [parent_edge[x] for x in bu[c:]][::-1]
            down = [parent_edge[x] for x in bv[c:]]
            tree_path = up + down
        # drop a possible duplicated edge at the divergence when up/down share
        # the same branch (cannot happen in a tree, but guard anyway)
        seen, dedup = set(), []
        for e in tree_path:
            if e not in seen:
                seen.add(e)
                dedup.append(e)
        loops.append(Loop(tie_edge=t, tree_edges=dedup, bus_path=bus_path))

    K = len(loops)
    coupling = np.eye(K, dtype=np.int64)
    for i in range(K):
        for j in range(i + 1, K):
            if set(loops[i].tree_edges) & set(loops[j].tree_edges):
                coupling[i, j] = coupling[j, i] = 1

    return LoopStructure(loops=loops, coupling_mask=coupling, tree_edges=tree_edges)
