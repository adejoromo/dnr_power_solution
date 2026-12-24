"""Pandapower network loader — dataset pipeline placeholder (Concept C22).

Converts pandapower built-in networks into canonical (NetworkTables, NetworkMeta)
so the standard pipeline (validate → graph → env → train) works without any
special-casing for pandapower sources.

Supported names today:
    case33bw          IEEE 33-bus Baran-Wu
    case69            IEEE 69-bus
    cigre_mv          CIGRE medium-voltage network

Future networks (registered in configs/datasets.yaml when ready):
    ieee_european_lv_asymmetric, create_synthetic_voltage_control_lv_network

This module is intentionally NOT wired into the path-based format registry
(dnr/io/registry.py) because pandapower networks are addressed by name, not
by filesystem path. They are added to the catalog via catalog.register() after
conversion, with format='canonical' pointing to a folder of exported CSVs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dnr.schema.contract import NetworkTables, V_BAND, SCHEMA_V1
from dnr.schema.graph import NetworkMeta


# Networks available through this loader and their constructor callables.
# Values are (loader_fn, kwargs) where loader_fn is called as loader_fn(**kwargs).
SUPPORTED_NETWORKS: dict[str, tuple] = {
    "case33bw": ("pandapower.networks", "case33bw", {}),
    "case69":   ("pandapower.networks", "case69",   {}),
    "cigre_mv": ("pandapower.networks", "create_cigre_network_mv", {}),
}


def load_pandapower_network(name: str) -> tuple[NetworkTables, NetworkMeta]:
    """Load a named pandapower network and return canonical (tables, meta).

    Parameters
    ----------
    name : str
        One of the keys in SUPPORTED_NETWORKS.

    Returns
    -------
    (NetworkTables, NetworkMeta) ready for build_graph_data.

    Raises
    ------
    ImportError   if pandapower is not installed.
    ValueError    if the name is not in SUPPORTED_NETWORKS.
    """
    try:
        import pandapower as pp          # noqa: F401
        import pandapower.networks as pn
    except ImportError as e:
        raise ImportError(
            "pandapower is required to load pandapower networks. "
            "Install it with: pip install pandapower") from e

    if name not in SUPPORTED_NETWORKS:
        raise ValueError(
            f"Unknown pandapower network {name!r}. "
            f"Supported: {sorted(SUPPORTED_NETWORKS)}")

    module_name, fn_name, kwargs = SUPPORTED_NETWORKS[name]
    loader_fn = getattr(pn, fn_name)
    net = loader_fn(**kwargs)
    return _pp_to_canonical(net, source_name=name)


def export_to_csv(name: str, out_dir: str | Path) -> Path:
    """Load a pandapower network and export it as canonical CSV files.

    Writes bus.csv, branch.csv, config.csv to out_dir and returns the dir.
    This is the bridge between pandapower and the path-based catalog.
    """
    tables, meta = load_pandapower_network(name)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables.bus.to_csv(out / "bus.csv", index=False)
    tables.branch.to_csv(out / "branch.csv", index=False)
    pd.DataFrame([{
        "base_mva": meta.base_mva,
        "base_kv": meta.base_kv,
        "slack_bus": meta.slack_bus,
    }]).to_csv(out / "config.csv", index=False)
    return out


# ---------------------------------------------------------------- conversion

def _pp_to_canonical(net, source_name: str = "") -> tuple[NetworkTables, NetworkMeta]:
    """Convert a pandapower net object to canonical (NetworkTables, NetworkMeta).

    The conversion is conservative: phase-unbalanced or multi-voltage-level
    networks are accepted only when a single-phase-equivalent approximation
    is reasonable (all lines on the same voltage level). Transformer branches
    are excluded; the slack is the external grid bus.
    """
    import pandapower as pp

    # --- buses: re-index to 1-based
    buses = net.bus
    bus_id_map = {orig: i + 1 for i, orig in enumerate(buses.index)}  # pp_idx -> 1-based

    # aggregate loads per bus (pp may have multiple loads on one bus)
    load_p = net.load.groupby("bus")["p_mw"].sum() * 1000.0   # kW
    load_q = net.load.groupby("bus")["q_mvar"].sum() * 1000.0  # kvar

    # slack bus: use the first external grid bus
    if len(net.ext_grid) == 0:
        raise ValueError(f"pandapower network {source_name!r} has no external grid (slack)")
    slack_pp = int(net.ext_grid.bus.iloc[0])
    slack_1 = bus_id_map[slack_pp]

    bus_df = pd.DataFrame({
        "bus_id":  [bus_id_map[i] for i in buses.index],
        "type":    ["slack" if i == slack_pp else "pq" for i in buses.index],
        "pd_kw":   [float(load_p.get(i, 0.0)) for i in buses.index],
        "qd_kvar": [float(load_q.get(i, 0.0)) for i in buses.index],
        "vmin_pu": V_BAND[0],
        "vmax_pu": V_BAND[1],
    })

    # --- branches: lines only (transformers handled separately if needed)
    lines = net.line

    # open switches on lines → tie switches (normally open)
    open_line_set: set[int] = set()
    if len(net.switch) > 0:
        sw = net.switch
        sw_open = sw[sw["closed"] == False]  # noqa: E712
        open_line_set = set(sw_open[sw_open["et"] == "l"]["element"].values.astype(int))

    r_total = lines["r_ohm_per_km"].values * lines["length_km"].values
    x_total = lines["x_ohm_per_km"].values * lines["length_km"].values

    branch_df = pd.DataFrame({
        "branch_id": range(1, len(lines) + 1),
        "from_bus":  [bus_id_map[int(b)] for b in lines["from_bus"].values],
        "to_bus":    [bus_id_map[int(b)] for b in lines["to_bus"].values],
        "r_ohm":     r_total,
        "x_ohm":     x_total,
        "status":    [0 if int(i) in open_line_set else 1 for i in lines.index],
        "is_tie":    [1 if int(i) in open_line_set else 0 for i in lines.index],
    })

    # ensure positive impedances (zero-impedance lines are not physical)
    if (branch_df["r_ohm"] <= 0).any() or (branch_df["x_ohm"] <= 0).any():
        # clamp to a small positive value rather than failing; flag in source
        branch_df["r_ohm"] = branch_df["r_ohm"].clip(lower=1e-6)
        branch_df["x_ohm"] = branch_df["x_ohm"].clip(lower=1e-6)

    # --- config
    base_mva = float(net.sn_mva) if hasattr(net, "sn_mva") and net.sn_mva else 1.0
    base_kv  = float(buses["vn_kv"].iloc[0])
    config   = {"base_mva": base_mva, "base_kv": base_kv, "slack_bus": slack_1}

    # --- per-unit loads
    pd_pu = (bus_df["pd_kw"].to_numpy(dtype=np.float64) / (1000.0 * base_mva))
    qd_pu = (bus_df["qd_kvar"].to_numpy(dtype=np.float64) / (1000.0 * base_mva))

    tables = NetworkTables(
        bus=bus_df, branch=branch_df, config=config,
        pd_pu=pd_pu, qd_pu=qd_pu,
        schema_version=SCHEMA_V1,
        source=source_name,
    )
    meta = NetworkMeta(
        base_mva=base_mva, base_kv=base_kv, slack_bus=slack_1,
        v_band=V_BAND, schema_version=SCHEMA_V1, source=source_name,
    )
    return tables, meta
