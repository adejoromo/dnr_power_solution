"""Generate the canonical IEEE 33-bus fixture from pandapower.networks.case33bw.

Writes three CSVs to data/ieee33/:
  bus.csv      - bus_id, type, pd_kw, qd_kvar, vmin_pu, vmax_pu
  branch.csv   - branch_id, from_bus, to_bus, r_ohm, x_ohm, status, is_tie
  config.csv   - base_mva, base_kv, slack_bus

The Baran-Wu network:
  - 33 buses, 12.66 kV, 1 slack at bus 0 (pandapower) -> bus_id 1 in canonical
  - 37 branches: 32 normally-closed sectionalizing + 5 normally-open ties
  - K = 5 fundamental loops (ties 32-36 in pandapower line index)
  - r/x in pandapower: r_ohm_per_km * length_km gives total ohms directly
    (pandapower case33bw stores length_km = 1.0 and r/x in ohm/km, so each
     column is already the per-unit branch ohm value x 1 km)

Run from repo root:
  python scripts/generate_ieee33.py
"""
from pathlib import Path

import pandas as pd
import pandapower.networks as pn

ROOT = Path(__file__).parent.parent
OUT = ROOT / "data" / "ieee33"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    net = pn.case33bw()

    # ------- bus table
    # pandapower uses 0-based bus indices; canonical schema uses 1-based bus_ids
    bus_rows = []
    for idx in net.bus.index:
        # loads attached to this bus
        loads = net.load[net.load.bus == idx]
        pd_kw = float(loads.p_mw.sum()) * 1000.0   # MW -> kW
        qd_kvar = float(loads.q_mvar.sum()) * 1000.0
        is_slack = idx in net.ext_grid.bus.values
        bus_rows.append({
            "bus_id":   idx + 1,            # 1-based
            "type":     "slack" if is_slack else "pq",
            "pd_kw":    pd_kw,
            "qd_kvar":  qd_kvar,
            "vmin_pu":  0.95,
            "vmax_pu":  1.05,
        })
    bus_df = pd.DataFrame(bus_rows)
    bus_df.to_csv(OUT / "bus.csv", index=False)
    print(f"bus.csv: {len(bus_df)} buses")

    # ------- branch table
    branch_rows = []
    for lid in net.line.index:
        row = net.line.loc[lid]
        status = 1 if bool(row.in_service) else 0
        is_tie = 0 if bool(row.in_service) else 1
        r_ohm = float(row.r_ohm_per_km) * float(row.length_km)
        x_ohm = float(row.x_ohm_per_km) * float(row.length_km)
        branch_rows.append({
            "branch_id": lid + 1,
            "from_bus":  int(row.from_bus) + 1,   # 1-based
            "to_bus":    int(row.to_bus) + 1,
            "r_ohm":     r_ohm,
            "x_ohm":     x_ohm,
            "status":    status,
            "is_tie":    is_tie,
        })
    branch_df = pd.DataFrame(branch_rows)
    branch_df.to_csv(OUT / "branch.csv", index=False)
    closed = branch_df[branch_df.status == 1]
    ties   = branch_df[branch_df.is_tie == 1]
    print(f"branch.csv: {len(branch_df)} branches "
          f"({len(closed)} closed, {len(ties)} ties)")

    # ------- config table
    base_mva = float(net.sn_mva) if hasattr(net, "sn_mva") and net.sn_mva else 100.0
    base_kv  = float(net.bus.vn_kv.iloc[0])
    slack_bus = int(net.ext_grid.bus.iloc[0]) + 1  # 1-based
    config_df = pd.DataFrame([{
        "base_mva":  base_mva,
        "base_kv":   base_kv,
        "slack_bus": slack_bus,
    }])
    config_df.to_csv(OUT / "config.csv", index=False)
    print(f"config.csv: base_mva={base_mva} MVA  base_kv={base_kv} kV  "
          f"slack={slack_bus}")

    print(f"\nIEEE 33-bus fixture written to {OUT}")
    print("Tie switch (from_bus -> to_bus) summary:")
    for _, t in ties.iterrows():
        print(f"  branch {int(t.branch_id):2d}: bus {int(t.from_bus):2d} "
              f"-- bus {int(t.to_bus):2d}  "
              f"r={t.r_ohm:.4f} Ω  x={t.x_ohm:.4f} Ω")


if __name__ == "__main__":
    main()
