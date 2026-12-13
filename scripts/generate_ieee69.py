"""Generate the canonical IEEE 69-bus fixture (Baran-Wu 1989).

Source: MATPOWER case69.m (branch impedances in ohms, loads in kW/kvar,
10 MVA base, 12.66 kV) plus the five standard reconfiguration tie switches
from the DNR benchmark literature (branches 69-73).

  69 buses, 73 branches: 68 normally-closed + 5 normally-open ties
  Total load: 3802.2 kW / 2694.6 kvar
  K = 5 fundamental loops
  Published base loss: ~225 kW (all ties open)
  Published optimum:   98.59 kW (open 14, 58, 61, 69, 70)

Run from repo root:
  python scripts/generate_ieee69.py
"""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "ieee69"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------- buses
# bus_id, pd_kw, qd_kvar   (from MATPOWER case69.m; bus 1 = slack)
BUS_LOADS = {
    1: (0, 0),        2: (0, 0),        3: (0, 0),
    4: (0, 0),         5: (0, 0),        6: (2.6, 2.2),
    7: (40.4, 30),     8: (75, 54),      9: (30, 22),
    10: (28, 19),      11: (145, 104),   12: (145, 104),
    13: (8, 5.5),      14: (8, 5.5),     15: (0, 0),
    16: (45.5, 30),    17: (60, 35),     18: (60, 35),
    19: (0, 0),        20: (1, 0.6),     21: (114, 81),
    22: (5.3, 3.5),    23: (0, 0),       24: (28, 20),
    25: (0, 0),        26: (14, 10),     27: (14, 10),
    28: (26, 18.6),    29: (26, 18.6),   30: (0, 0),
    31: (0, 0),        32: (0, 0),       33: (14, 10),
    34: (19.5, 14),    35: (6, 4),       36: (26, 18.6),
    37: (26, 18.6),    38: (0, 0),       39: (24, 17),
    40: (24, 17),      41: (1.2, 1),     42: (0, 0),
    43: (6, 4.3),      44: (0, 0),       45: (39.2, 26.3),
    46: (39.2, 26.3),  47: (0, 0),       48: (79, 56.4),
    49: (384.7, 274.5), 50: (384.7, 274.5), 51: (40.5, 28.3),
    52: (3.6, 2.7),    53: (4.3, 3.5),   54: (26.4, 19),
    55: (24, 17.2),    56: (0, 0),       57: (0, 0),
    58: (0, 0),        59: (100, 72),    60: (0, 0),
    61: (1244, 888),  62: (32, 23),     63: (0, 0),
    64: (227, 162),    65: (59, 42),     66: (18, 13),
    67: (18, 13),      68: (28, 20),     69: (28, 20),
}

# ---------------------------------------------------------------- branches
# (from, to, r_ohm, x_ohm) — sectionalizing, normally closed
BRANCHES = [
    (1, 2, 0.0005, 0.0012), (2, 3, 0.0005, 0.0012),
    (3, 4, 0.0015, 0.0036), (4, 5, 0.0251, 0.0294),
    (5, 6, 0.366, 0.1864), (6, 7, 0.381, 0.1941),
    (7, 8, 0.0922, 0.047), (8, 9, 0.0493, 0.0251),
    (9, 10, 0.819, 0.2707), (10, 11, 0.1872, 0.0619),
    (11, 12, 0.7114, 0.2351), (12, 13, 1.03, 0.34),
    (13, 14, 1.044, 0.34), (14, 15, 1.058, 0.3496),
    (15, 16, 0.1966, 0.065), (16, 17, 0.3744, 0.1238),
    (17, 18, 0.0047, 0.0016), (18, 19, 0.3276, 0.1083),
    (19, 20, 0.2106, 0.069), (20, 21, 0.3416, 0.1129),
    (21, 22, 0.014, 0.0046), (22, 23, 0.1591, 0.0526),
    (23, 24, 0.3463, 0.1145), (24, 25, 0.7488, 0.2475),
    (25, 26, 0.3089, 0.1021), (26, 27, 0.1732, 0.0572),
    (3, 28, 0.0044, 0.0108), (28, 29, 0.064, 0.1565),
    (29, 30, 0.3978, 0.1315), (30, 31, 0.0702, 0.0232),
    (31, 32, 0.351, 0.116), (32, 33, 0.839, 0.2816),
    (33, 34, 1.708, 0.5646), (34, 35, 1.474, 0.4873),
    (3, 36, 0.0044, 0.0108), (36, 37, 0.064, 0.1565),
    (37, 38, 0.1053, 0.123), (38, 39, 0.0304, 0.0355),
    (39, 40, 0.0018, 0.0021), (40, 41, 0.7283, 0.8509),
    (41, 42, 0.31, 0.3623), (42, 43, 0.041, 0.0478),
    (43, 44, 0.0092, 0.0116), (44, 45, 0.1089, 0.1373),
    (45, 46, 0.0009, 0.0012), (4, 47, 0.0034, 0.0084),
    (47, 48, 0.0851, 0.2083), (48, 49, 0.2898, 0.7091),
    (49, 50, 0.0822, 0.2011), (8, 51, 0.0928, 0.0473),
    (51, 52, 0.3319, 0.114), (9, 53, 0.174, 0.0886),
    (53, 54, 0.203, 0.1034), (54, 55, 0.2842, 0.1447),
    (55, 56, 0.2813, 0.1433), (56, 57, 1.59, 0.5337),
    (57, 58, 0.7837, 0.263), (58, 59, 0.3042, 0.1006),
    (59, 60, 0.3861, 0.1172), (60, 61, 0.5075, 0.2585),
    (61, 62, 0.0974, 0.0496), (62, 63, 0.145, 0.0738),
    (63, 64, 0.7105, 0.3619), (64, 65, 1.041, 0.5302),
    (11, 66, 0.2012, 0.0611), (66, 67, 0.0047, 0.0014),
    (12, 68, 0.7394, 0.2444), (68, 69, 0.0047, 0.0016),
]

# tie switches (normally open): (from, to, r_ohm, x_ohm)
# Standard Baran-Wu 69-bus reconfiguration ties, high-impedance
# interconnections per the benchmark convention.
TIES = [
    (11, 66, 0.5, 0.5),
    (13, 20, 0.5, 0.5),
    (15, 69, 0.5, 0.5),
    (27, 54, 0.5, 0.5),
    (39, 48, 0.5, 0.5),
]

BASE_MVA, BASE_KV, SLACK = 10.0, 12.66, 1


def main():
    bus_rows = []
    for bid in range(1, 70):
        pd_kw, qd_kvar = BUS_LOADS[bid]
        bus_rows.append({
            "bus_id": bid,
            "type": "slack" if bid == SLACK else "pq",
            "pd_kw": pd_kw,
            "qd_kvar": qd_kvar,
            "vmin_pu": 0.95, "vmax_pu": 1.05,
        })
    bus = pd.DataFrame(bus_rows)
    total = round(bus["pd_kw"].sum(), 1)
    assert 3800 < total < 3805, total
    assert abs(bus["qd_kvar"].sum() - 2694.6) < 0.5, bus["qd_kvar"].sum()

    branch_rows = []
    bid = 1
    for (f, t, r, x) in BRANCHES:
        branch_rows.append({"branch_id": bid, "from_bus": f, "to_bus": t,
                            "r_ohm": r, "x_ohm": x,
                            "status": 1, "is_tie": 0})
        bid += 1
    for (f, t, r, x) in TIES:
        branch_rows.append({"branch_id": bid, "from_bus": f, "to_bus": t,
                            "r_ohm": r, "x_ohm": x,
                            "status": 0, "is_tie": 1})
        bid += 1
    branch = pd.DataFrame(branch_rows)

    bus.to_csv(OUT / "bus.csv", index=False)
    branch.to_csv(OUT / "branch.csv", index=False)
    pd.DataFrame([{"base_mva": BASE_MVA, "base_kv": BASE_KV,
                   "slack_bus": SLACK}]).to_csv(OUT / "config.csv", index=False)
    print(f"ieee69: {len(bus)} buses, {len(branch)} branches "
          f"({len(BRANCHES)} closed, {len(TIES)} ties)")

    # ---- validate (ALG 1-3)
    from dnr.io.csv_canonical import validate_and_load
    from dnr.schema.graph import build_graph_data
    from dnr.schema.loops import find_fundamental_loops
    from dnr.solvers.bfs_balanced import BFSSweepSolver

    tables, meta = validate_and_load(OUT)
    g = build_graph_data(tables, meta)
    ls = find_fundamental_loops(g)
    print(f"K = {ls.K} loops, tree edges = {len(ls.tree_edges)} "
          f"(N-1 = {g.n_buses - 1})")

    sol = BFSSweepSolver().solve(g)
    print(f"base loss: {sol.P_loss_kw:.2f} kW  v_min: {sol.v_min:.5f}  "
          f"sweeps: {sol.sweeps}")
    print("(published base: ~225 kW, v_min ~0.9908 for this system)")
    for i, lp in enumerate(ls.loops):
        u, v = int(g.edge_index[0, lp.tie_edge]), int(g.edge_index[1, lp.tie_edge])
        print(f"  loop {i+1}: tie bus {u+1}-{v+1}, "
              f"path {len(lp.tree_edges)} edges")


if __name__ == "__main__":
    main()
