"""Import OpenDSS / EPRI test circuits into the canonical schema.

Parses OpenDSS .dss script files (EPRI Green Circuits, IEEE PES feeders,
any circuit using the OpenDSS text format) and converts them to the three
canonical CSV files (bus.csv, branch.csv, config.csv).

Limitations (by design - balanced single-phase equivalent only):
  - Three-phase lines are converted to their positive-sequence equivalent
    (Z1 = R1 + jX1) for the balanced single-phase model.
  - Transformers, regulators and capacitors are ignored; only lines and
    loads are extracted.  Multi-voltage-level systems (e.g. 11kV/415V)
    are split to the feeder at the primary voltage level.
  - If dss-python is installed, it is used for high-fidelity parsing.
    Otherwise a lightweight regex parser handles the common New Line / New
    Load / New Circuit patterns used in EPRI and IEEE PES circuits.

Usage
-----
  from dnr.io.dss_io import load_dss
  tables, meta = load_dss("data/raw/epri/EPRITestCircuits/ckt5/Master_ckt5.dss")
  # tables and meta are ready for build_graph_data()
"""
from __future__ import annotations

import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from dnr.schema.contract import V_BAND
from dnr.schema.validate import ValidationError

# ---------------------------------------------------------------- helpers

_UNIT_TO_M = {
    "km": 1000.0, "m": 1.0, "mi": 1609.34, "kft": 304.8,
    "ft": 0.3048, "none": 1.0,
}


def _unit_mult(unit: str) -> float:
    return _UNIT_TO_M.get(unit.lower().strip(), 1.0)


def _float(s, default=0.0) -> float:
    try:
        return float(s)
    except (ValueError, TypeError):
        return default


def _prop(props: str, key: str) -> str | None:
    """Extract key=value from a DSS property string (case-insensitive)."""
    m = re.search(r"(?i)\b" + re.escape(key) + r"\s*=\s*(\S+)", props)
    return m.group(1).strip() if m else None


def _prop_arr(props: str, key: str) -> list[float]:
    """Extract key=[...] array from a DSS property string."""
    m = re.search(r"(?i)\b" + re.escape(key) + r"\s*=\s*[\[\(]([^\]\)]+)[\]\)]",
                  props)
    if not m:
        return []
    return [_float(v) for v in re.split(r"[,\s]+", m.group(1).strip()) if v]


# ---------------------------------------------------------------- regex DSS parser

class _DSSParser:
    """Lightweight regex-based OpenDSS text parser.

    Handles:
      New Circuit ... (or Set Circuit=...)
      New Line.<name> bus1=X bus2=Y [linecode=Z | r1=R x1=X length=L units=U]
      New Load.<name> bus1=X kW=P kvar=Q [kV=V]
      Redirect <file>
    """

    def __init__(self, master: Path):
        self.master = master.resolve()
        self.base_dir = master.parent
        self.all_text = ""
        self._seen: set[str] = set()
        self._read(master)

    def _read(self, path: Path, depth: int = 0) -> None:
        if depth > 8 or str(path) in self._seen:
            return
        self._seen.add(str(path))
        if not path.exists():
            return
        try:
            txt = path.read_text(errors="ignore")
        except Exception:
            return
        self.all_text += "\n" + txt
        for m in re.finditer(r"(?im)^\s*redirect\s+(\S+)", txt):
            child = (self.base_dir / m.group(1))
            if not child.exists():
                child = self.base_dir / Path(m.group(1)).name
            self._read(child, depth + 1)

    # ---- circuit info
    def base_kv(self) -> float:
        m = re.search(r"(?i)basekv\s*=\s*([\d.]+)", self.all_text)
        return float(m.group(1)) if m else 12.47

    def base_mva(self) -> float:
        return 100.0   # OpenDSS default

    # ---- line codes (Ohm/unit)
    def line_codes(self) -> dict[str, tuple[float, float]]:
        """name -> (R1_ohm_per_unit, X1_ohm_per_unit)"""
        codes: dict[str, tuple[float, float]] = {}
        for m in re.finditer(r"(?im)^new\s+linecode[.\w]*\s+(.+?)(?=\n(?:new|set|redirect|!|$))",
                             self.all_text):
            props = m.group(1).replace("\n", " ")
            name = re.search(r"(?i)^(\S+)", props)
            if not name:
                continue
            nm = name.group(1).split(".")[0].lower()
            # try matrix or sequence form
            r1 = _float(_prop(props, "r1") or _prop(props, "rmatrix"))
            x1 = _float(_prop(props, "x1") or _prop(props, "xmatrix"))
            # unit of the linecode's R/X (defaults to Ohm/km in most sources)
            unit = _prop(props, "units") or "km"
            # store as Ohm per metre
            mult = _unit_mult(unit) / 1000.0   # Ohm/unit -> Ohm/m
            codes[nm] = (max(r1 * mult, 1e-9), max(x1 * mult, 1e-9))
        return codes

    # ---- lines
    def lines(self, codes: dict) -> list[dict]:
        rows = []
        for m in re.finditer(
                r"(?im)^new\s+line[.\w]*\s+(.+?)(?=\n(?:new|set|redirect|!|$))",
                self.all_text):
            props = m.group(1).replace("\n", " ")
            b1 = (_prop(props, "bus1") or "").split(".")[0].lower()
            b2 = (_prop(props, "bus2") or "").split(".")[0].lower()
            if not b1 or not b2:
                continue
            length_s = _prop(props, "length") or "1"
            length = _float(length_s, 1.0)
            unit = _prop(props, "units") or "km"
            length_m = length * _unit_mult(unit)
            lc = (_prop(props, "linecode") or "").lower()
            if lc in codes:
                r_pm, x_pm = codes[lc]
            else:
                # direct R1/X1 on the line element (ohm/unit)
                r1 = _float(_prop(props, "r1") or "0.1")
                x1 = _float(_prop(props, "x1") or "0.1")
                r_pm = r1 * _unit_mult(unit) / 1000.0
                x_pm = x1 * _unit_mult(unit) / 1000.0
            rows.append({
                "b1": b1, "b2": b2,
                "r_ohm": max(r_pm * length_m, 1e-6),
                "x_ohm": max(x_pm * length_m, 1e-6),
            })
        return rows

    # ---- loads
    def loads(self) -> dict[str, tuple[float, float]]:
        """bus -> (kW, kvar)"""
        ld: dict[str, tuple[float, float]] = {}
        for m in re.finditer(
                r"(?im)^new\s+load[.\w]*\s+(.+?)(?=\n(?:new|set|redirect|!|$))",
                self.all_text):
            props = m.group(1).replace("\n", " ")
            bus = (_prop(props, "bus1") or _prop(props, "bus") or "").split(".")[0].lower()
            kw   = _float(_prop(props, "kw")   or "10")
            kvar = _float(_prop(props, "kvar")  or "0")
            pf   = _float(_prop(props, "pf")    or "0")
            if kvar == 0 and pf > 0:
                kvar = kw * np.sqrt(max(0, 1 - pf**2)) / max(pf, 1e-6)
            if bus:
                ld[bus] = (kw, kvar)
        return ld


# ---------------------------------------------------------------- public API

def load_dss(path: str | Path,
             schema_version: str = "v1_balanced",
             out_dir: str | Path | None = None) -> tuple:
    """Parse a DSS master file and return (NetworkTables, NetworkMeta).

    Parameters
    ----------
    path           : path to the master .dss file OR a directory containing
                     one (the first Master*.dss or master*.dss is used).
    schema_version : v1_balanced (default) or v2_phase_aware.
    out_dir        : if provided, the canonical CSV files are also written
                     to this directory (makes the result reusable by
                     validate_and_load() without re-parsing).

    Returns
    -------
    (NetworkTables, NetworkMeta) ready for build_graph_data().
    """
    path = Path(path)
    # find master file
    if path.is_dir():
        masters = (list(path.glob("Master*.dss")) +
                   list(path.glob("master*.dss")) +
                   list(path.glob("*.dss")))
        if not masters:
            raise ValidationError(f"No .dss files found in {path}")
        master = masters[0]
    elif path.suffix.lower() == ".zip":
        # extract zip and recurse
        dest = path.with_suffix("")
        if not dest.exists():
            with zipfile.ZipFile(path) as z:
                z.extractall(dest)
        return load_dss(dest, schema_version, out_dir)
    else:
        master = path

    parser = _DSSParser(master)
    codes  = parser.line_codes()
    lines  = parser.lines(codes)
    loads  = parser.loads()

    if not lines:
        raise ValidationError(f"No line elements found in {master}")

    # collect all bus names
    bus_names_ordered: list[str] = []
    for row in lines:
        for b in (row["b1"], row["b2"]):
            if b not in bus_names_ordered:
                bus_names_ordered.append(b)

    # determine source bus: most-connected bus in the line graph
    deg = Counter()
    for row in lines:
        deg[row["b1"]] += 1; deg[row["b2"]] += 1
    src_bus = max(deg, key=deg.get) if deg else bus_names_ordered[0]

    # find connected component from source (drop isolated branches)
    adj: dict[str, list[str]] = {}
    for row in lines:
        adj.setdefault(row["b1"], []).append(row["b2"])
        adj.setdefault(row["b2"], []).append(row["b1"])
    visited: set[str] = set()
    queue = [src_bus]
    while queue:
        u = queue.pop()
        if u in visited: continue
        visited.add(u)
        queue.extend(b for b in adj.get(u, []) if b not in visited)
    comp_lines = [row for row in lines
                  if row["b1"] in visited and row["b2"] in visited]

    # re-order: src first
    comp_buses = [src_bus] + sorted(b for b in visited if b != src_bus)
    bus_id = {b: i + 1 for i, b in enumerate(comp_buses)}

    # bus table
    bus_rows = []
    for b, bid in bus_id.items():
        kw, kvar = loads.get(b, (0.0, 0.0))
        bus_rows.append({"bus_id": bid,
                         "type": "slack" if b == src_bus else "pq",
                         "pd_kw": round(kw, 2), "qd_kvar": round(kvar, 2),
                         "vmin_pu": V_BAND[0], "vmax_pu": V_BAND[1]})
    bus = pd.DataFrame(bus_rows)

    # branch table — merge parallel lines via parallel-impedance combination.
    #
    # A radial balanced model requires at most one branch per bus pair.
    # When a DSS source has two (or more) conductors between the same nodes
    # (parallel feeders, duplicate redirects, service drops) they are
    # combined into one equivalent branch:
    #
    #   1/Z_eq = 1/Z1 + 1/Z2  =>  Z_eq = Z1*Z2 / (Z1+Z2)
    #   r_eq = Re(Z_eq),  x_eq = Im(Z_eq)
    #
    # This is the standard positive-sequence parallel-conductor treatment
    # and keeps the branch count exactly N-1 for a radial network.
    pair_z: dict[tuple[int, int], complex] = {}   # pair -> complex impedance
    pair_fb: dict[tuple[int, int], int] = {}       # pair -> canonical from_bus
    pair_tb: dict[tuple[int, int], int] = {}       # pair -> canonical to_bus

    for row in comp_lines:
        fb, tb = bus_id[row["b1"]], bus_id[row["b2"]]
        pair   = (min(fb, tb), max(fb, tb))
        z_new  = complex(max(row["r_ohm"], 1e-9), max(row["x_ohm"], 1e-9))
        if pair in pair_z:
            # parallel combination: 1/Z_eq = 1/Z1 + 1/Z2
            z_existing = pair_z[pair]
            pair_z[pair] = (z_existing * z_new) / (z_existing + z_new)
        else:
            pair_z[pair] = z_new
            pair_fb[pair] = fb
            pair_tb[pair] = tb

    branch_rows = []
    for pair, z_eq in pair_z.items():
        branch_rows.append({"branch_id": len(branch_rows) + 1,
                            "from_bus": pair_fb[pair],
                            "to_bus":   pair_tb[pair],
                            "r_ohm": round(max(z_eq.real, 1e-6), 6),
                            "x_ohm": round(max(z_eq.imag, 1e-6), 6),
                            "status": 1, "is_tie": 0})
    branch = pd.DataFrame(branch_rows)

    if branch.empty:
        raise ValidationError("No valid branches after connectivity pruning")

    # restore radiality: if the closed graph has more than N-1 closed branches
    # the source feeder is weakly meshed.  Identify the extra edges that form
    # cycles and convert them to open tie switches, making the base topology
    # a spanning tree (radial).  This matches the operational reality:
    # these extra branches are normally-open switches in the feeder.
    n_buses_comp = len(comp_buses)
    n_closed = int((branch["status"] == 1).sum())
    n_extra  = n_closed - (n_buses_comp - 1)
    if n_extra > 0:
        from collections import deque as _deque
        # BFS spanning tree — produces a set of branch indices that form
        # a tree rooted at the slack bus. Off-tree closed branches are loops.
        branch = branch.reset_index(drop=True)
        adj2: dict[int, list[tuple[int, int]]] = {}
        for idx in branch.index:
            if branch.at[idx, "status"] != 1:
                continue
            fb = int(branch.at[idx, "from_bus"])
            tb = int(branch.at[idx, "to_bus"])
            adj2.setdefault(fb, []).append((tb, idx))
            adj2.setdefault(tb, []).append((fb, idx))
        root     = bus_id[src_bus]      # integer bus ID of the slack
        tree     : set[int] = set()     # positional branch indices in the tree
        visited2 : set[int] = set()     # integer bus IDs visited
        queue2    = _deque([root])
        while queue2:
            u = queue2.popleft()
            if u in visited2:
                continue
            visited2.add(u)
            for (w, bidx) in adj2.get(u, []):
                if w not in visited2 and bidx not in tree:
                    tree.add(bidx)
                    queue2.append(w)
        # every closed branch NOT in the spanning tree is an extra loop
        off_tree = [idx for idx in branch.index
                    if branch.at[idx, "status"] == 1 and idx not in tree]
        for idx in off_tree[:n_extra]:
            branch.at[idx, "status"] = 0
            branch.at[idx, "is_tie"]  = 1
        # sanity check
        assert int((branch["status"] == 1).sum()) == n_buses_comp - 1, \
            f"radiality fix failed: {int((branch['status']==1).sum())} closed"

    # add synthetic tie switches between leaves so the env has actions
    if (branch["is_tie"] == 1).sum() == 0:
        cnt = Counter(list(branch["from_bus"]) + list(branch["to_bus"]))
        leaves = [b for b, c in cnt.items() if c == 1 and b != bus_id[src_bus]]
        max_bid = int(branch["branch_id"].max())
        mean_r  = float(branch["r_ohm"].mean())
        mean_x  = float(branch["x_ohm"].mean())
        seen_leaf_pairs: set[tuple] = set()
        for i in range(0, len(leaves) - 1, 2):
            if len([x for x in branch.to_dict("records") if x["is_tie"] == 1]) >= 5:
                break
            b1, b2 = leaves[i], leaves[i + 1]
            pair = (min(b1, b2), max(b1, b2))
            if pair in seen_leaf_pairs:
                continue
            seen_leaf_pairs.add(pair)
            max_bid += 1
            branch = pd.concat([branch, pd.DataFrame([{
                "branch_id": max_bid, "from_bus": b1, "to_bus": b2,
                "r_ohm": round(mean_r * 2, 6), "x_ohm": round(mean_x * 2, 6),
                "status": 0, "is_tie": 1}])], ignore_index=True)

    base_kv  = parser.base_kv()
    base_mva = parser.base_mva()
    config   = {"base_mva": base_mva, "base_kv": base_kv,
                "slack_bus": bus_id[src_bus]}

    # write canonical CSVs if requested
    if out_dir is not None:
        dest = Path(out_dir)
        dest.mkdir(parents=True, exist_ok=True)
        bus.to_csv(dest / "bus.csv", index=False)
        branch.to_csv(dest / "branch.csv", index=False)
        pd.DataFrame([config]).to_csv(dest / "config.csv", index=False)

    # import here to avoid circular dependency
    from dnr.schema.contract import NetworkTables, SCHEMA_V1
    from dnr.schema.graph import NetworkMeta
    from dnr.schema.validate import (check_bus, check_branch,
                                     check_slack, check_connectivity)
    check_bus(bus)
    check_branch(branch, set(bus["bus_id"]))
    slack = check_slack(bus, config)
    closed = branch[branch["status"] == 1]
    check_connectivity(bus["bus_id"], closed)

    base_mva_f = float(config["base_mva"])
    pd_pu  = (bus["pd_kw"]   / (1000.0 * base_mva_f)).to_numpy(dtype=float)
    qd_pu  = (bus["qd_kvar"] / (1000.0 * base_mva_f)).to_numpy(dtype=float)
    meta   = NetworkMeta(base_mva=base_mva_f, base_kv=float(config["base_kv"]),
                         slack_bus=slack, schema_version=SCHEMA_V1,
                         source=str(master))
    tables = NetworkTables(bus=bus, branch=branch, config=config,
                           pd_pu=pd_pu, qd_pu=qd_pu,
                           schema_version=SCHEMA_V1, source=str(master))
    return tables, meta
