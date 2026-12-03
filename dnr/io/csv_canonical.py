"""ALG 1: validate_and_load — any upload whose columns match the alias table
becomes canonical NetworkTables + NetworkMeta. Complexity O(N + E) with a
union-find pass for connectivity. Rejection messages name the offending
column and the closest alias (Concept C22, Appendix A).
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from dnr.schema.contract import (ALIASES, BUS_TYPE_MAP, CANONICAL, SCHEMA_V1,
                                 SCHEMA_V2, STATUS_MAP, TABLE_FILES, TIE_MAP,
                                 V_BAND, NetworkTables, normalize_header)
from dnr.schema.graph import NetworkMeta
from dnr.schema import validate as V


def _resolve_files(upload_path: str | Path) -> dict[str, Path]:
    p = Path(upload_path)
    if p.is_file() and p.suffix.lower() == ".zip":
        dest = p.with_suffix("")
        if not dest.exists():
            with zipfile.ZipFile(p) as z:
                z.extractall(dest)
        p = dest
    if not p.is_dir():
        raise V.ValidationError(f"upload path is neither a directory nor a zip: {p}")
    out = {}
    lowered = {f.name.lower(): f for f in p.iterdir() if f.is_file()}
    for table, names in TABLE_FILES.items():
        for n in names:
            if n in lowered:
                out[table] = lowered[n]
                break
        else:
            raise V.ValidationError(
                f"missing file for table '{table}': expected one of {list(names)} "
                f"in {p} (found: {sorted(x.name for x in p.iterdir())})")
    return out


def _map_columns(df: pd.DataFrame, table: str) -> pd.DataFrame:
    """Map source headers through the alias table; scale values; rename."""
    alias = ALIASES[table]
    out = df.copy()
    scale = {}
    for src in df.columns:
        for candidate in (normalize_header(src),
                          normalize_header(src).replace("(", "").replace(")", "")):
            if candidate in alias:
                target, factor = alias[candidate]
                out = out.rename(columns={src: target})
                if factor != 1.0:
                    scale[target] = factor
                break
    for col, factor in scale.items():
        out[col] = pd.to_numeric(out[col], errors="raise") * factor

    optional = {"bus": {"type", "vmin_pu", "vmax_pu", "phase"},
                "branch": {"branch_id", "phase_a", "phase_b", "phase_c"},
                "config": set()}
    required = [c for c in CANONICAL[table] if c not in optional.get(table, set())]
    miss = [c for c in required if c not in out.columns]
    if miss:
        for m in miss:
            best = min(df.columns,
                       key=lambda s: abs(len(normalize_header(s)) - len(m)))
            raise V.ValidationError(
                f"{table}: column '{m}' missing (nearest source header: '{best}')")
    return out


def _norm_status(v) -> int:
    if isinstance(v, (int, float, np.integer, np.floating)):
        return int(v)
    s = str(v).strip().lower()
    if s in STATUS_MAP:
        return STATUS_MAP[s]
    raise V.ValidationError(f"status value not understood: {v!r}")


def _norm_tie(v) -> int:
    if isinstance(v, (int, float, np.integer, np.floating)):
        return int(v)
    s = str(v).strip().lower()
    if s in TIE_MAP:
        return TIE_MAP[s]
    raise V.ValidationError(f"is_tie value not understood: {v!r}")


def _norm_type(v) -> str:
    s = str(v).strip().lower()
    return BUS_TYPE_MAP.get(s, "pq")


def validate_and_load(upload_path: str | Path,
                      schema_version: str = SCHEMA_V1) -> tuple[NetworkTables, NetworkMeta]:
    """ALG 1. Returns (NetworkTables, NetworkMeta)."""
    if schema_version not in (SCHEMA_V1, SCHEMA_V2):
        raise V.ValidationError(f"unknown schema_version: {schema_version}")

    files = _resolve_files(upload_path)

    bus = _map_columns(pd.read_csv(files["bus"]), "bus")
    branch = _map_columns(pd.read_csv(files["branch"]), "branch")
    config_df = _map_columns(pd.read_csv(files["config"]), "config")

    # ---- normalize value domains
    bus["bus_id"] = bus["bus_id"].astype(int)
    if "type" in bus:
        bus["type"] = bus["type"].map(_norm_type)
    else:
        bus["type"] = "pq"
    for c in ("pd_kw", "qd_kvar"):
        bus[c] = pd.to_numeric(bus[c], errors="raise")
    if "vmin_pu" not in bus:
        bus["vmin_pu"] = V_BAND[0]
    if "vmax_pu" not in bus:
        bus["vmax_pu"] = V_BAND[1]

    branch["from_bus"] = branch["from_bus"].astype(int)
    branch["to_bus"] = branch["to_bus"].astype(int)
    branch["status"] = branch["status"].map(_norm_status).astype(int)
    branch["is_tie"] = branch["is_tie"].map(_norm_tie).astype(int)
    if "branch_id" not in branch:
        branch.insert(0, "branch_id", range(1, len(branch) + 1))

    config = {}
    for k in CANONICAL["config"]:
        if k in config_df.columns:
            config[k] = float(config_df[k].iloc[0])
    if "slack_bus" in config:
        config["slack_bus"] = int(config["slack_bus"])

    # ---- physical checks (fail loudly, Concept C22)
    V.check_bus(bus)
    V.check_branch(branch, set(bus["bus_id"]))
    slack = V.check_slack(bus, config)
    closed = branch[branch["status"] == 1]
    V.check_connectivity(bus["bus_id"], closed)

    # ---- per-unit conversion (units contract, Concept C1)
    base_mva = config["base_mva"]
    pd_pu = (bus["pd_kw"] / (1000.0 * base_mva)).to_numpy(dtype=np.float64)
    qd_pu = (bus["qd_kvar"] / (1000.0 * base_mva)).to_numpy(dtype=np.float64)

    meta = NetworkMeta(base_mva=base_mva, base_kv=config["base_kv"],
                       slack_bus=slack, v_band=V_BAND,
                       schema_version=schema_version, source=str(upload_path))
    tables = NetworkTables(bus=bus[CANONICAL["bus"]],
                           branch=branch[CANONICAL["branch"]], config=config,
                           pd_pu=pd_pu, qd_pu=qd_pu,
                           schema_version=schema_version, source=str(upload_path))
    return tables, meta
