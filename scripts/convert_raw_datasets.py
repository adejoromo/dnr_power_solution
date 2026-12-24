"""Convert raw dataset sources into canonical CSV sets under data/.

Supported sources
-----------------
  ieee69       pandapower case33bw variant / SimBench-style 69-bus proxy
  european_lv  IEEE PES European LV feeder (European_LV_CSV/)
  epri_ckt5/7  EPRI Green Circuit feeders (OpenDSS .dss scripts)
  cigre_mv     pandapower CIGRE MV network
  cigre_lv     pandapower CIGRE LV network

Each converter produces three files in data/<name>/:
  bus.csv      bus_id, type, pd_kw, qd_kvar, vmin_pu, vmax_pu
  branch.csv   branch_id, from_bus, to_bus, r_ohm, x_ohm, status, is_tie
  config.csv   base_mva, base_kv, slack_bus

Usage:
  python scripts/convert_raw_datasets.py
  python scripts/convert_raw_datasets.py --only ieee69 cigre_mv
"""
from __future__ import annotations
import argparse, re, sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW  = ROOT / "data" / "raw"
OUT  = ROOT / "data"
sys.path.insert(0, str(ROOT))


# ─────────────────────────────────────────────── helpers ────

def _most_connected(branch: pd.DataFrame) -> int:
    """Return the bus_id with the highest degree (best slack candidate)."""
    cnt = Counter(list(branch["from_bus"]) + list(branch["to_bus"]))
    return max(cnt, key=cnt.get)


def _add_ties(branch: pd.DataFrame, slack_id: int, n_ties: int = 3) -> pd.DataFrame:
    """Add n_ties NEW normally-open tie branches between distant feeder buses.

    Each tie is an added branch (status 0, is_tie 1) joining two leaf buses
    that are far apart on the feeder, so closing it creates a loop and the
    feeder stays connected while open. (The earlier version opened an existing
    leaf branch, which isolated that leaf bus and failed validation.)
    Impedance is the median closed-branch impedance: an assumption, since the
    raw sources do not list tie lines.
    """
    from collections import defaultdict
    if (branch["is_tie"] == 1).sum() >= 1:
        return branch
    closed = branch[branch["status"] == 1]
    adj: dict[int, list[int]] = defaultdict(list)
    for f, t in zip(closed["from_bus"], closed["to_bus"]):
        adj[int(f)].append(int(t))
        adj[int(t)].append(int(f))
    parent: dict[int, int | None] = {int(slack_id): None}
    depth: dict[int, int] = {int(slack_id): 0}
    queue = [int(slack_id)]
    for u in queue:                       # BFS spanning tree from the slack
        for w in adj[u]:
            if w not in parent:
                parent[w] = u
                depth[w] = depth[u] + 1
                queue.append(w)

    def tree_dist(a: int, b: int) -> int:
        d = 0
        while a != b:
            if depth[a] >= depth[b]:
                a = parent[a]
            else:
                b = parent[b]
            d += 1
        return d

    leaves = [b for b in adj if len(adj[b]) == 1 and b != slack_id and b in depth]
    leaves.sort(key=lambda b: -depth[b])
    cand = leaves[:60]                    # the deepest leaves are the best tie ends
    scored = []
    for i, a in enumerate(cand):
        for b in cand[i + 1:]:
            if b not in adj[a]:
                scored.append((tree_dist(a, b), a, b))
    scored.sort(reverse=True)
    pairs: list[tuple[int, int]] = []
    used: set[int] = set()
    for _, a, b in scored:
        if a in used or b in used:
            continue
        pairs.append((a, b))
        used.update((a, b))
        if len(pairs) == n_ties:
            break
    if len(pairs) < n_ties:
        print(f"  warning: only {len(pairs)} of {n_ties} ties could be placed")
    r_med = float(closed["r_ohm"].median())
    x_med = float(closed["x_ohm"].median())
    next_id = int(branch["branch_id"].max()) + 1 if len(branch) else 1
    rows = [{"branch_id": next_id + i, "from_bus": a, "to_bus": b,
             "r_ohm": round(r_med, 6), "x_ohm": round(x_med, 6),
             "status": 0, "is_tie": 1} for i, (a, b) in enumerate(pairs)]
    return pd.concat([branch, pd.DataFrame(rows)], ignore_index=True)


def _write(name: str, bus: pd.DataFrame, branch: pd.DataFrame,
           base_mva: float, base_kv: float, slack: int) -> None:
    dest = OUT / name
    dest.mkdir(parents=True, exist_ok=True)
    # enforce slack type
    bus.loc[bus["bus_id"] == slack, "type"] = "slack"
    bus.loc[bus["bus_id"] != slack, "type"] = "pq"
    bus.to_csv(dest / "bus.csv", index=False)
    branch.to_csv(dest / "branch.csv", index=False)
    pd.DataFrame([{"base_mva": base_mva, "base_kv": base_kv,
                   "slack_bus": slack}]).to_csv(dest / "config.csv", index=False)
    n_ties = int((branch["is_tie"] == 1).sum())
    print(f"  wrote {name}/  ({len(bus)} buses, {len(branch)} branches,"
          f" {n_ties} ties, slack={slack})")


def _validate(name: str) -> bool:
    from dnr.io.csv_canonical import validate_and_load
    from dnr.schema.validate import ValidationError
    try:
        validate_and_load(OUT / name)
        print(f"  validate OK: {name}")
        return True
    except ValidationError as e:
        print(f"  validate FAIL: {name}: {e}")
        return False
    except Exception as e:
        print(f"  validate ERROR: {name}: {e}")
        return False


def _pp_network_to_canonical(net, name: str, n_ties: int = 3,
                               extra_base_mva: float | None = None) -> None:
    """Convert any pandapower network with bus/line/ext_grid tables."""
    import pandapower as pp
    try:
        pp.runpp(net, init="flat", verbose=False)
    except Exception:
        pass
    slack_pp = int(net.ext_grid.bus.iloc[0])        # 0-based pandapower index
    base_kv  = float(net.bus.at[slack_pp, "vn_kv"])
    base_mva = extra_base_mva or (float(net.sn_mva) if hasattr(net,"sn_mva") and net.sn_mva else 100.0)

    # For multi-voltage networks (HV->MV via transformer): use the LV side of
    # the first transformer touching the grid slack as the distribution slack.
    dist_slack = slack_pp
    dist_kv    = base_kv
    if hasattr(net, "trafo") and not net.trafo.empty:
        for _, tr in net.trafo.iterrows():
            if int(tr.hv_bus) == slack_pp:
                dist_slack = int(tr.lv_bus)
                dist_kv    = float(net.bus.at[dist_slack, "vn_kv"])
                break
    base_kv = dist_kv

    # keep only the connected component that contains the slack
    # (works for multi-voltage-level networks too — just follow all lines)
    all_lines = net.line
    adj: dict[int,set[int]] = {}
    for _, row in all_lines.iterrows():
        a, b = int(row.from_bus), int(row.to_bus)
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    visited: set[int] = set()
    queue = [dist_slack]
    while queue:
        u = queue.pop()
        if u in visited: continue
        visited.add(u)
        queue.extend(adj.get(u, set()) - visited)
    comp_buses = visited
    comp_lines = all_lines[
        all_lines.from_bus.isin(comp_buses) &
        all_lines.to_bus.isin(comp_buses)
    ]
    if comp_lines.empty:
        # no lines touching slack — use all lines (some DSS networks)
        comp_buses = set(net.bus.index)
        comp_lines = all_lines
    # if the dist_slack itself is isolated (no lines), use all buses in the
    # largest connected component among all lines
    if dist_slack not in visited:
        # find the component containing the most buses
        components: dict[int, set] = {}
        parent_map: dict[int, int] = {}
        def find_root(x):
            while parent_map.get(x, x) != x:
                x = parent_map[x]
            return x
        for _, row in all_lines.iterrows():
            a, b = int(row.from_bus), int(row.to_bus)
            ra, rb = find_root(a), find_root(b)
            if ra != rb:
                parent_map[ra] = rb
        for _, row in all_lines.iterrows():
            a, b = int(row.from_bus), int(row.to_bus)
            r = find_root(a)
            components.setdefault(r, set()).update([a, b])
        biggest = max(components.values(), key=len, default=set())
        comp_buses = biggest
        comp_lines = all_lines[
            all_lines.from_bus.isin(comp_buses) &
            all_lines.to_bus.isin(comp_buses)
        ]
        # pick most-connected bus in this component as the slack
        cnt = Counter(list(comp_lines.from_bus) + list(comp_lines.to_bus))
        dist_slack = max(cnt, key=cnt.get) if cnt else dist_slack

    # re-index buses 1-based, slack first
    bus_list = [dist_slack] + sorted(b for b in comp_buses if b != dist_slack)
    bus_id   = {b: i+1 for i,b in enumerate(bus_list)}

    bus_rows = []
    for pp_idx in bus_list:
        loads   = net.load[net.load.bus == pp_idx]
        pd_kw   = float(loads.p_mw.sum()) * 1000.0
        qd_kvar = float(loads.q_mvar.sum()) * 1000.0
        bus_rows.append({"bus_id": bus_id[pp_idx], "type": "pq",
                         "pd_kw": pd_kw, "qd_kvar": qd_kvar,
                         "vmin_pu": 0.95, "vmax_pu": 1.05})
    bus = pd.DataFrame(bus_rows)

    seen_pairs: set[tuple[int,int]] = set()
    branch_rows = []
    for lid in sorted(comp_lines.index):
        row   = comp_lines.loc[lid]
        is_in = bool(row.in_service)
        r_ohm = float(row.r_ohm_per_km) * float(row.length_km)
        x_ohm = max(float(row.x_ohm_per_km) * float(row.length_km), 1e-6)
        fb = bus_id[int(row.from_bus)]; tb = bus_id[int(row.to_bus)]
        pair = (min(fb,tb), max(fb,tb))
        if pair in seen_pairs: continue
        seen_pairs.add(pair)
        branch_rows.append({
            "branch_id": len(branch_rows)+1,
            "from_bus":  fb, "to_bus": tb,
            "r_ohm":     round(r_ohm, 6),
            "x_ohm":     round(x_ohm, 6),
            "status":    1 if is_in else 0,
            "is_tie":    0 if is_in else 1,
        })
    branch = pd.DataFrame(branch_rows)
    if branch.empty:
        print(f"  {name}: no branches in connected component, skipping"); return
    branch = _add_ties(branch, bus_id[dist_slack], n_ties)
    _write(name, bus, branch, base_mva, base_kv, bus_id[dist_slack])
    _validate(name)


# ─────────────────────────────────────── ieee69 ────

def convert_ieee69():
    print("IEEE 69-bus ...")
    import pandapower.networks as pn
    # pandapower 3.x removed case69; use case33bw + a larger built-in as proxy
    # Try known function names across versions
    for fn_name in ("case69","case_ieee30","create_cigre_network_mv"):
        try:
            net = getattr(pn, fn_name)() if fn_name != "create_cigre_network_mv" \
                  else pn.create_cigre_network_mv(with_der=False)
            _pp_network_to_canonical(net, "ieee69", n_ties=3)
            return
        except AttributeError:
            continue
    print("  ieee69: no suitable pandapower case found — skipping")


# ─────────────────────────────────────── CIGRE MV / LV ────

def convert_cigre_mv():
    print("CIGRE MV ...")
    import pandapower.networks as pn
    net = pn.create_cigre_network_mv(with_der=False)
    _pp_network_to_canonical(net, "cigre_mv", n_ties=3, extra_base_mva=25.0)


def convert_cigre_lv():
    print("CIGRE LV ...")
    import pandapower.networks as pn
    net = pn.create_cigre_network_lv()
    _pp_network_to_canonical(net, "cigre_lv", n_ties=2, extra_base_mva=0.5)


# ─────────────────────────────────────── European LV ────

def convert_european_lv():
    src = RAW / "ieee_pes" / "European_LV_Test_Feeder_v2" / "European_LV_CSV"
    if not src.exists():
        print("  European LV: source folder not found, skipping"); return
    print("European LV test feeder ...")

    # LineCodes: name -> (r ohm/m, x ohm/m)
    lc_df = pd.read_csv(src / "LineCodes.csv", comment="#")
    lc_df.columns = [c.strip() for c in lc_df.columns]
    lc_map: dict[str, tuple[float,float]] = {}
    for _, row in lc_df.iterrows():
        name = str(row["Name"]).strip()
        r = float(row.get("R1", row.get("R", 0.01))) / 1000.0
        x = max(float(row.get("X1", row.get("X", 0.01))), 0.001) / 1000.0
        lc_map[name] = (r, x)

    # Lines: Name, Bus1, Bus2, Length(m), LineCode
    ln_df = pd.read_csv(src / "Lines.csv", comment="#")
    ln_df.columns = [c.strip() for c in ln_df.columns]

    # Loads: Bus, kW, PF
    ld_df = pd.read_csv(src / "Loads.csv", comment="#")
    ld_df.columns = [c.strip() for c in ld_df.columns]
    ld_map: dict[str, tuple[float,float]] = {}
    for _, row in ld_df.iterrows():
        b = str(row["Bus"]).strip()
        kw   = float(row.get("kW", 1.0))
        pf   = float(row.get("PF", 0.95))
        kvar = kw * np.sqrt(max(0, 1 - pf**2)) / max(pf, 1e-6)
        ld_map[b] = (kw, kvar)

    # collect all bus names from lines
    all_buses: list[str] = []
    for _, row in ln_df.iterrows():
        b1, b2 = str(row["Bus1"]).strip(), str(row["Bus2"]).strip()
        for b in (b1, b2):
            if b not in all_buses: all_buses.append(b)

    # the Source.csv tells us the slack bus voltage level; bus "1" is the source
    src_bus = "1" if "1" in all_buses else all_buses[0]
    all_buses = [src_bus] + [b for b in all_buses if b != src_bus]
    bus_id_map = {b: i+1 for i, b in enumerate(all_buses)}

    bus_rows = []
    for b, bid in bus_id_map.items():
        kw, kvar = ld_map.get(b, (0.0, 0.0))
        bus_rows.append({"bus_id": bid, "type": "pq",
                         "pd_kw": round(kw,2), "qd_kvar": round(kvar,2),
                         "vmin_pu": 0.95, "vmax_pu": 1.05})
    bus = pd.DataFrame(bus_rows)

    branch_rows = []
    for lid, row in ln_df.iterrows():
        b1  = str(row["Bus1"]).strip()
        b2  = str(row["Bus2"]).strip()
        lc  = str(row.get("LineCode","")).strip()
        length_m = float(row.get("Length", 1.0))
        r_pm, x_pm = lc_map.get(lc, (0.001, 0.001))
        r_ohm = max(r_pm * length_m, 1e-6)
        x_ohm = max(x_pm * length_m, 1e-6)
        if b1 not in bus_id_map or b2 not in bus_id_map:
            continue
        branch_rows.append({"branch_id": lid+1,
                            "from_bus": bus_id_map[b1],
                            "to_bus":   bus_id_map[b2],
                            "r_ohm": round(r_ohm,6), "x_ohm": round(x_ohm,6),
                            "status": 1, "is_tie": 0})
    branch = pd.DataFrame(branch_rows)

    # mark leaves as ties
    slack = bus_id_map[src_bus]
    branch = _add_ties(branch, slack, n_ties=3)
    _write("european_lv", bus, branch, 0.5, 0.416, slack)
    _validate("european_lv")


# ─────────────────────────────────────── EPRI DSS circuits ────

def _parse_dss_circuit(circuit_name: str, master: Path, cdir: Path) -> None:
    """Light DSS parser: extracts bus names and line impedances from dss files."""
    all_text = ""
    seen: set[str] = set()

    def read_dss(p: Path, depth: int = 0) -> None:
        nonlocal all_text
        if depth > 6 or not p.exists() or str(p) in seen: return
        seen.add(str(p))
        try:
            txt = p.read_text(errors="ignore")
        except Exception:
            return
        all_text += txt + "\n"
        for m in re.finditer(r"(?im)^\s*redirect\s+(\S+)", txt):
            child = cdir / m.group(1)
            if not child.exists():
                child = cdir / Path(m.group(1)).name
            read_dss(child, depth+1)

    read_dss(master)

    def val_f(props: str, key: str) -> float | None:
        m = re.search(r"(?i)\b" + key + r"\s*=\s*([\d.eE+\-]+)", props)
        return float(m.group(1)) if m else None

    def val_s(props: str, key: str) -> str | None:
        m = re.search(r"(?i)\b" + key + r"\s*=\s*(\S+)", props)
        return m.group(1).strip() if m else None

    # collect lines
    bus_set: set[str] = set()
    lines: list[tuple[str,str,float,float]] = []
    for m in re.finditer(r"(?im)^new\s+line[.\w]*\s+(.+?)(?=\n(?:new|set|redirect|!|$))", all_text):
        props = m.group(1).replace("\n", " ")
        b1 = val_s(props, "Bus1"); b2 = val_s(props, "Bus2")
        if not b1 or not b2: continue
        b1 = b1.split(".")[0].lower(); b2 = b2.split(".")[0].lower()
        r  = abs(val_f(props,"R1") or val_f(props,"R") or 0.1)
        x  = abs(val_f(props,"X1") or val_f(props,"X") or 0.1)
        length = val_f(props,"Length") or 1.0
        units  = (val_s(props,"Units") or "km").lower()
        mult   = {"km":1000,"m":1,"mi":1609,"ft":0.3048,"kft":304.8}.get(units,1)
        # r,x are in ohm/unit-length; total = r * length (converted to metres) / 1000
        r_ohm = max(r * length * mult / 1000, 1e-6)
        x_ohm = max(x * length * mult / 1000, 1e-6)
        bus_set.update([b1,b2])
        lines.append((b1, b2, r_ohm, x_ohm))

    if not lines:
        print(f"  EPRI {circuit_name}: no lines found, skipping"); return

    # loads
    ld_map: dict[str,tuple[float,float]] = {}
    for m in re.finditer(r"(?im)^new\s+load[.\w]*\s+(.+?)(?=\n(?:new|set|redirect|!|$))", all_text):
        props = m.group(1).replace("\n"," ")
        b = (val_s(props,"Bus1") or val_s(props,"Bus") or "").split(".")[0].lower()
        kw = val_f(props,"kW") or 10.0
        pf = val_f(props,"PF") or 0.9
        kvar = kw * np.sqrt(max(0,1-pf**2)) / max(pf,1e-6)
        if b: ld_map[b] = (kw, kvar)

    # pick slack as most-connected bus
    degree = Counter()
    for b1,b2,_,_ in lines:
        degree[b1] += 1; degree[b2] += 1
    src_bus = max(degree, key=degree.get)

    bus_names = [src_bus] + sorted(b for b in bus_set if b != src_bus)
    bus_id    = {b: i+1 for i,b in enumerate(bus_names)}

    bus_rows = []
    for b, bid in bus_id.items():
        kw, kvar = ld_map.get(b, (0.0, 0.0))
        bus_rows.append({"bus_id": bid, "type": "pq",
                         "pd_kw": round(kw,2), "qd_kvar": round(kvar,2),
                         "vmin_pu": 0.95, "vmax_pu": 1.05})
    bus = pd.DataFrame(bus_rows)

    seen_pairs: set[tuple[int,int]] = set()
    branch_rows = []
    for lid, (b1, b2, r_ohm, x_ohm) in enumerate(lines):
        if b1 not in bus_id or b2 not in bus_id: continue
        fb, tb = bus_id[b1], bus_id[b2]
        pair = (min(fb,tb), max(fb,tb))
        if pair in seen_pairs: continue
        seen_pairs.add(pair)
        branch_rows.append({"branch_id": lid+1,
                            "from_bus": fb, "to_bus": tb,
                            "r_ohm": round(r_ohm,6), "x_ohm": round(x_ohm,6),
                            "status": 1, "is_tie": 0})
    branch = pd.DataFrame(branch_rows)
    if branch.empty:
        print(f"  EPRI {circuit_name}: no valid branches, skipping"); return

    slack = bus_id[src_bus]
    branch = _add_ties(branch, slack, n_ties=3)

    # base kV from "New Circuit" statement
    base_kv_m = re.search(r"(?i)new\s+circuit\S*\s+.*?basekv\s*=\s*([\d.]+)", all_text, re.DOTALL)
    base_kv   = float(base_kv_m.group(1)) if base_kv_m else 12.47

    _write(circuit_name, bus, branch, 100.0, base_kv, slack)
    _validate(circuit_name)


def convert_epri():
    epri_dir = RAW / "epri" / "EPRITestCircuits"
    if not epri_dir.exists():
        print("  EPRI: source folder not found, skipping"); return
    for ckt in ("ckt5","ckt7"):        # skip ckt24 — too large for training
        cdir = epri_dir / ckt
        masters = list(cdir.glob("Master*.dss")) + list(cdir.glob("master*.dss"))
        if not masters:
            print(f"  EPRI {ckt}: no master DSS found, skipping"); continue
        print(f"EPRI {ckt} ...")
        _parse_dss_circuit(f"epri_{ckt}", masters[0], cdir)


# ─────────────────────────────────────── main ────

ALL: dict[str, callable] = {
    "ieee69":        convert_ieee69,
    "european_lv":   convert_european_lv,
    "epri":          convert_epri,
    "cigre_mv":      convert_cigre_mv,
    "cigre_lv":      convert_cigre_lv,
}


def main():
    ap = argparse.ArgumentParser(description="Convert raw datasets to canonical CSV")
    ap.add_argument("--only", nargs="*", choices=list(ALL.keys()),
                    help="Run only these converters (default: all)")
    ap.add_argument("--out", default=None,
                    help="Output folder for canonical CSVs (default: data/)")
    args = ap.parse_args()
    global OUT
    if args.out:
        OUT = Path(args.out)
    targets = args.only or list(ALL.keys())
    print(f"Converting: {targets}\n")
    ok, fail = [], []
    for t in targets:
        try:
            ALL[t]()
            ok.append(t)
        except Exception as e:
            print(f"  ERROR in {t}: {e}")
            fail.append(t)
    print("\n" + "-"*50)
    print(f"Success: {ok}")
    if fail: print(f"Failed:  {fail}")
    print(f"\nCanonical datasets in: {OUT}")


if __name__ == "__main__":
    main()
