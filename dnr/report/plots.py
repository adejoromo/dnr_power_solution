"""Voltage profile, network graph and metric card data for the report.

Produces JSON-ready data structures so the UI renders without server-side
matplotlib. All chart data is returned as plain dicts/lists that the
browser canvas and SVG code can consume directly.
"""
from __future__ import annotations

import math
import numpy as np

from dnr.schema.contract import V_BAND

V_LO, V_HI = V_BAND


# ---------------------------------------------------------------- voltage profile

def voltage_profile_data(before_sol, after_sol, bus_ids) -> dict:
    """Series data for the voltage profile bar/line chart."""
    labels   = [str(int(b)) for b in bus_ids]
    before_v = np.abs(before_sol.V).tolist() if before_sol.V is not None else []
    after_v  = np.abs(after_sol.V).tolist()  if after_sol.V  is not None else []
    # mark buses that were below the band before but are OK after
    improved = [
        i for i in range(len(before_v))
        if before_v and after_v
        and before_v[i] < V_LO and after_v[i] >= V_LO
    ]
    still_low = [
        i for i in range(len(after_v))
        if after_v and after_v[i] < V_LO
    ]
    return {
        "labels":     labels,
        "before":     [round(v, 5) for v in before_v],
        "after":      [round(v, 5) for v in after_v],
        "band":       {"min": V_LO, "max": V_HI},
        "improved":   improved,
        "still_low":  still_low,
    }


# ---------------------------------------------------------------- loss bar chart

def loss_bar_data(before_sol, after_sol, ref_loss_kw=None) -> dict:
    """Data for the before / after / reference loss bar chart."""
    bars = [
        {"label": "Before",    "value": round(before_sol.P_loss_kw, 2),
         "color": "#ef4444"},
        {"label": "After",     "value": round(after_sol.P_loss_kw,  2),
         "color": "#16a34a"},
    ]
    if ref_loss_kw is not None:
        bars.append({"label": "Reference", "value": round(float(ref_loss_kw), 2),
                     "color": "#f59e0b"})
    return {"bars": bars, "unit": "kW"}


# ---------------------------------------------------------------- network graph

def _radial_layout(n_buses: int, edge_index, status, slack: int) -> list[dict]:
    """
    BFS-based radial layout: slack at centre, children radiating outward.
    Returns list of {id, x, y} dicts with values in [-1, 1].
    """
    adj: dict[int, list[int]] = {}
    for e in range(len(status)):
        if status[e] == 1:
            a, b = int(edge_index[0, e]), int(edge_index[1, e])
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)

    pos = {slack: (0.0, 0.0)}
    visited = {slack}
    queue = [(slack, 0)]
    layers: dict[int, list[int]] = {0: [slack]}
    parent: dict[int, int] = {}

    while queue:
        node, depth = queue.pop(0)
        for nb in adj.get(node, []):
            if nb not in visited:
                visited.add(nb)
                parent[nb] = node
                layers.setdefault(depth + 1, []).append(nb)
                queue.append((nb, depth + 1))

    # any disconnected nodes (open ties) get a fixed position
    for i in range(n_buses):
        if i not in visited:
            layers.setdefault(99, []).append(i)

    max_depth = max(layers.keys())
    for depth, nodes in layers.items():
        r = depth / max(max_depth, 1)
        n = len(nodes)
        for k, node in enumerate(nodes):
            angle = (2 * math.pi * k / n) + (depth * 0.3)
            pos[node] = (round(r * math.cos(angle), 4),
                         round(r * math.sin(angle), 4))

    return [{"id": i, "x": pos.get(i, (0, 0))[0],
                       "y": pos.get(i, (0, 0))[1]}
            for i in range(n_buses)]


def network_graph_data(g, before_sol, after_sol, actions, tables=None) -> dict:
    """
    Full network topology for the interactive network graph panel.

    Returns:
      nodes  — id, label, x, y, v_before, v_after, is_slack, load_kw
      edges  — id, source, dest, r_ohm, x_ohm,
               status_before, status_after, is_tie,
               changed (true if this edge was switched),
               label  (bus_a-bus_b)
    """
    N, E = g.n_buses, g.n_edges
    slack = g.bus_pos(g.meta.slack_bus)

    # build before/after status arrays
    status_before = g.status.copy()
    status_after  = g.status.copy()
    for a in (actions or []):
        status_after[a.tie_edge]  = 1
        status_after[a.open_edge] = 0

    node_positions = _radial_layout(N, g.edge_index, status_before, slack)
    v_before = np.abs(before_sol.V).tolist() if before_sol.V is not None \
               else [1.0] * N
    v_after  = np.abs(after_sol.V).tolist()  if after_sol.V  is not None \
               else [1.0] * N
    load_kw  = (g.node_feats[:, 1] * g.meta.base_mva * 1000.0).tolist()

    nodes = []
    for i in range(N):
        bus_id = int(g.bus_ids[i])
        nodes.append({
            "id":        i,
            "label":     str(bus_id),
            "x":         node_positions[i]["x"],
            "y":         node_positions[i]["y"],
            "v_before":  round(v_before[i], 5),
            "v_after":   round(v_after[i],  5),
            "is_slack":  (i == slack),
            "load_kw":   round(load_kw[i], 2),
            "below_band_before": bool(v_before[i] < V_LO),
            "below_band_after":  bool(v_after[i]  < V_LO),
        })

    # collect switched edges from the action list
    switched_edges = set()
    for a in (actions or []):
        switched_edges.add(a.tie_edge)
        switched_edges.add(a.open_edge)

    edges = []
    Z_base = (g.meta.base_kv * 1000.0) ** 2 / (g.meta.base_mva * 1e6)
    for e in range(E):
        src, dst = int(g.edge_index[0, e]), int(g.edge_index[1, e])
        r_ohm = round(float(g.edge_feats[e, 0]) * Z_base, 4)
        x_ohm = round(float(g.edge_feats[e, 1]) * Z_base, 4)
        sb = int(status_before[e])
        sa = int(status_after[e])
        edges.append({
            "id":             e,
            "source":         src,
            "dest":           dst,
            "label":          f"{int(g.bus_ids[src])}-{int(g.bus_ids[dst])}",
            "r_ohm":          r_ohm,
            "x_ohm":          x_ohm,
            "is_tie":         bool(g.is_tie[e]),
            "status_before":  sb,
            "status_after":   sa,
            "changed":        bool(e in switched_edges),
        })

    return {
        "nodes":   nodes,
        "edges":   edges,
        "meta": {
            "base_kv":   g.meta.base_kv,
            "base_mva":  g.meta.base_mva,
            "slack_bus": int(g.bus_ids[slack]),
            "n_buses":   N,
            "n_ties":    g.n_ties,
        },
    }


# ---------------------------------------------------------------- metric cards

def metric_cards_data(report) -> list[dict]:
    b, a = report.before, report.after
    gap_label = getattr(report, "gap_label", "")
    gap = getattr(report, "gap", None)
    ref = getattr(report, "ref_loss_kw", None)
    return [
        {"label": "Loss before",
         "value": f"{b.P_loss_kw:.1f} kW",
         "sub":   "baseline"},
        {"label": "Loss after",
         "value": f"{a.P_loss_kw:.1f} kW",
         "sub":   f"{float(report.loss_reduction_pct):.1f}% reduction",
         "highlight": True},
        {"label": "v_min after",
         "value": f"{a.v_min:.4f} pu",
         "sub":   f"before {b.v_min:.4f} pu",
         "warn":  a.v_min < V_LO},
        {"label": "Band fraction",
         "value": f"{a.band_fraction:.3f}",
         "sub":   f"buses in {V_LO:.2f}–{V_HI:.2f} pu"},
        {"label": f"Gap ({gap_label or '—'})",
         "value": f"{gap*100:.2f}%" if gap is not None else "—",
         "sub":   f"ref {float(ref):.1f} kW" if ref else ""},
        {"label": "Switch ops",
         "value": str(a.switch_ops),
         "sub":   f"tier {getattr(report, 'tier_reached', 1)}"},
        {"label": "Wall time",
         "value": f"{getattr(report, 'wall_s', 0):.2f} s",
         "sub":   "solve + audit"},
    ]


# ---------------------------------------------------------------- matplotlib PNG export

def to_png(report, before_sol, after_sol, bus_ids) -> bytes | None:
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt, io
        data = voltage_profile_data(before_sol, after_sol, bus_ids)
        fig, axes = plt.subplots(1, 2, figsize=(14, 4))

        # voltage profile
        xs = range(len(data["labels"]))
        axes[0].plot(xs, data["before"], "b--", label="Before", lw=1)
        axes[0].plot(xs, data["after"],  "g-",  label="After",  lw=1.5)
        axes[0].axhline(V_LO, color="r", ls=":", lw=0.8)
        axes[0].axhline(V_HI, color="r", ls=":", lw=0.8, label="Band")
        axes[0].set_xlabel("Bus ID"); axes[0].set_ylabel("Voltage (pu)")
        axes[0].set_title("Voltage Profile"); axes[0].legend(fontsize=8)

        # loss bar chart
        lb = loss_bar_data(before_sol, after_sol,
                           getattr(report, "ref_loss_kw", None))
        labels = [b["label"] for b in lb["bars"]]
        vals   = [b["value"] for b in lb["bars"]]
        colors = [b["color"] for b in lb["bars"]]
        axes[1].bar(labels, vals, color=colors)
        axes[1].set_ylabel("Active power loss (kW)")
        axes[1].set_title("Loss Comparison")
        for i, v in enumerate(vals):
            axes[1].text(i, v + 1, f"{v:.1f}", ha="center", fontsize=9)

        fig.suptitle(f"{getattr(report, 'network', '')} — "
                     f"{float(getattr(report, 'loss_reduction_pct', 0)):.1f}% "
                     f"loss reduction", fontsize=11)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        return buf.getvalue()
    except ImportError:
        return None
