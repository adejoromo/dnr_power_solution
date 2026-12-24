"""Canonical data schema, column aliases and schema versioning (ALG 1, Appendix A).

Single source of truth for:
- the canonical bus/branch/config column sets,
- the header alias table (source header -> canonical column, with value scaling),
- the service voltage band 0.95-1.05 pu (Concept C3),
- the schema versions v1_balanced / v2_phase_aware (Concept C22).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

# ---------------------------------------------------------------- constants

V_BAND = (0.95, 1.05)  # pu, single source of truth (Concept C3)
# literature optimum of the IEEE 33-bus base case (Baran-Wu, 5 ties). Used only
# to report gaps, never as a training target.
KNOWN_OPTIMUM_IEEE33_KW = 139.55  # kW

SCHEMA_V1 = "v1_balanced"
SCHEMA_V2 = "v2_phase_aware"
SCHEMA_VERSIONS = (SCHEMA_V1, SCHEMA_V2)

# canonical column sets (Appendix A, Table 4)
CANONICAL = {
    "bus": ["bus_id", "type", "pd_kw", "qd_kvar", "vmin_pu", "vmax_pu"],
    "branch": ["branch_id", "from_bus", "to_bus", "r_ohm", "x_ohm", "status", "is_tie"],
    "config": ["base_mva", "base_kv", "slack_bus"],
}

# v2 (phase-aware) extends the same names with phase columns
PHASE_COLUMNS = {"bus": ["phase"], "branch": ["phase_a", "phase_b", "phase_c"]}

# ---------------------------------------------------------------- aliases

# header (normalized: lowercase, spaces/dashes->underscore) -> (canonical, scale)
ALIASES: dict[str, dict[str, tuple[str, float]]] = {
    "bus": {
        "bus_id": ("bus_id", 1.0), "bus": ("bus_id", 1.0), "id": ("bus_id", 1.0),
        "node": ("bus_id", 1.0), "busid": ("bus_id", 1.0), "bus_no": ("bus_id", 1.0),
        "type": ("type", 1.0), "bus_type": ("type", 1.0),
        "pd_kw": ("pd_kw", 1.0), "pd_(kw)": ("pd_kw", 1.0), "p_(kw)": ("pd_kw", 1.0),
        "pload_kw": ("pd_kw", 1.0), "pl": ("pd_kw", 1.0), "load_kw": ("pd_kw", 1.0),
        "p_kw": ("pd_kw", 1.0), "pd": ("pd_kw", 1.0),
        "pd_mw": ("pd_kw", 1000.0), "p_(mw)": ("pd_kw", 1000.0), "p_mw": ("pd_kw", 1000.0),
        "qd_kvar": ("qd_kvar", 1.0), "qd_(kvar)": ("qd_kvar", 1.0), "q_(kvar)": ("qd_kvar", 1.0),
        "qload_kvar": ("qd_kvar", 1.0), "q_kvar": ("qd_kvar", 1.0), "qd": ("qd_kvar", 1.0),
        "qd_mvar": ("qd_kvar", 1000.0), "q_mvar": ("qd_kvar", 1000.0),
        "vmin_pu": ("vmin_pu", 1.0), "vmin": ("vmin_pu", 1.0),
        "vmax_pu": ("vmax_pu", 1.0), "vmax": ("vmax_pu", 1.0),
        "phase": ("phase", 1.0),
    },
    "branch": {
        "branch_id": ("branch_id", 1.0), "branch": ("branch_id", 1.0),
        "line_id": ("branch_id", 1.0), "id": ("branch_id", 1.0),
        "from_bus": ("from_bus", 1.0), "from": ("from_bus", 1.0), "f": ("from_bus", 1.0),
        "frombus": ("from_bus", 1.0), "fb": ("from_bus", 1.0), "bus_from": ("from_bus", 1.0),
        "to_bus": ("to_bus", 1.0), "to": ("to_bus", 1.0), "t": ("to_bus", 1.0),
        "tobus": ("to_bus", 1.0), "tb": ("to_bus", 1.0), "bus_to": ("to_bus", 1.0),
        "r_ohm": ("r_ohm", 1.0), "r": ("r_ohm", 1.0), "res": ("r_ohm", 1.0),
        "resistance": ("r_ohm", 1.0), "r_ohms": ("r_ohm", 1.0),
        "x_ohm": ("x_ohm", 1.0), "x": ("x_ohm", 1.0), "react": ("x_ohm", 1.0),
        "reactance": ("x_ohm", 1.0), "x_ohms": ("x_ohm", 1.0),
        "status": ("status", 1.0), "sw": ("status", 1.0), "state": ("status", 1.0),
        "closed": ("status", 1.0), "in_service": ("status", 1.0),
        "is_tie": ("is_tie", 1.0), "tie": ("is_tie", 1.0), "tieswitch": ("is_tie", 1.0),
        "no": ("is_tie", 1.0), "normally_open": ("is_tie", 1.0), "n_o": ("is_tie", 1.0),
    },
    "config": {
        "base_mva": ("base_mva", 1.0), "sbase": ("base_mva", 1.0),
        "base_mva_(mva)": ("base_mva", 1.0), "mva_base": ("base_mva", 1.0),
        "base_kv": ("base_kv", 1.0), "vbase": ("base_kv", 1.0),
        "kv_base": ("base_kv", 1.0), "v_base": ("base_kv", 1.0),
        "slack_bus": ("slack_bus", 1.0), "slack": ("slack_bus", 1.0),
        "substation": ("slack_bus", 1.0), "source_bus": ("slack_bus", 1.0),
        "ref_bus": ("slack_bus", 1.0),
    },
}

# table file names accepted for each logical table (case-insensitive)
TABLE_FILES = {
    "bus": ("bus.csv", "buses.csv", "bus_table.csv"),
    "branch": ("branch.csv", "branches.csv", "line.csv", "lines.csv"),
    "config": ("config.csv", "configuration.csv", "system.csv"),
}

# value normalizations for string-typed columns
STATUS_MAP = {"closed": 1, "close": 1, "in": 1, "in_service": 1, "1": 1, "true": 1, "yes": 1,
             "open": 0, "out": 0, "out_of_service": 0, "0": 0, "false": 0, "no": 0}
TIE_MAP = {"yes": 1, "y": 1, "1": 1, "true": 1, "no": 0, "n": 0, "0": 0, "false": 0}
BUS_TYPE_MAP = {"slack": "slack", "ref": "slack", "reference": "slack", "substation": "slack",
                "pq": "pq", "load": "pq", "": "pq"}


def normalize_header(h: str) -> str:
    """lowercase, strip, spaces/dashes/parens content -> underscore form."""
    h = str(h).strip().lower().replace(" ", "_").replace("-", "_")
    return h


# ---------------------------------------------------------------- records


@dataclass
class NetworkTables:
    """Canonical, validated tables ready for build_graph_data (ALG 2 input)."""
    bus: pd.DataFrame                 # bus_id, type, pd_kw, qd_kvar, vmin_pu, vmax_pu
    branch: pd.DataFrame             # branch_id, from_bus, to_bus, r_ohm, x_ohm, status, is_tie
    config: dict                      # base_mva, base_kv, slack_bus
    pd_pu: object = None              # per-unit active loads (computed at load time)
    qd_pu: object = None
    schema_version: str = SCHEMA_V1
    source: str = ""
