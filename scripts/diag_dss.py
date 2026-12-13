"""Diagnose the dss_io radiality fix by tracing intermediate state."""
import sys, shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT   = Path(__file__).resolve().parents[1]
MASTER = ROOT/"data/raw/epri/EPRITestCircuits/ckt7/Master_ckt7.dss"

# ---- parse without the full pipeline so we can inspect branch table mid-way
from dnr.io.dss_io import _DSSParser
import pandas as pd
from collections import Counter, deque

p     = _DSSParser(MASTER)
codes = p.line_codes()
raw   = p.lines(codes)
loads = p.loads()
print(f"Raw lines from parser: {len(raw)}")

# build bus-id map (same as load_dss)
bus_names_ordered = []
for row in raw:
    for b in (row['b1'], row['b2']):
        if b not in bus_names_ordered:
            bus_names_ordered.append(b)

deg = Counter()
for row in raw:
    deg[row['b1']] += 1
    deg[row['b2']] += 1
src_bus = max(deg, key=deg.get)
print(f"src_bus='{src_bus}'  degree={deg[src_bus]}")

# connectivity BFS
adj0 = {}
for row in raw:
    adj0.setdefault(row['b1'],[]).append(row['b2'])
    adj0.setdefault(row['b2'],[]).append(row['b1'])
visited0 = set(); q0 = deque([src_bus])
while q0:
    u = q0.popleft()
    if u in visited0: continue
    visited0.add(u)
    q0.extend(b for b in adj0.get(u,[]) if b not in visited0)
comp_buses = [src_bus] + sorted(b for b in visited0 if b != src_bus)
bus_id = {b: i+1 for i,b in enumerate(comp_buses)}
N = len(comp_buses)
print(f"connected component: {N} buses")

comp_lines = [r for r in raw if r['b1'] in visited0 and r['b2'] in visited0]
print(f"lines in component:  {len(comp_lines)}")

# parallel-impedance merge (same as load_dss)
pair_z, pair_fb, pair_tb = {}, {}, {}
for row in comp_lines:
    fb, tb = bus_id[row['b1']], bus_id[row['b2']]
    pair = (min(fb,tb), max(fb,tb))
    z_new = complex(max(row['r_ohm'],1e-9), max(row['x_ohm'],1e-9))
    if pair in pair_z:
        z_ex = pair_z[pair]
        pair_z[pair] = z_ex * z_new / (z_ex + z_new)
    else:
        pair_z[pair] = z_new
        pair_fb[pair] = fb
        pair_tb[pair] = tb

print(f"unique bus pairs:    {len(pair_z)}  (N-1={N-1}, extra={len(pair_z)-(N-1)})")

# build branch DataFrame
branch_rows = []
for pair, z_eq in pair_z.items():
    branch_rows.append({'branch_id': len(branch_rows)+1,
                        'from_bus': pair_fb[pair], 'to_bus': pair_tb[pair],
                        'r_ohm': round(max(z_eq.real,1e-6),6),
                        'x_ohm': round(max(z_eq.imag,1e-6),6),
                        'status': 1, 'is_tie': 0})
branch = pd.DataFrame(branch_rows)
print(f"branch DataFrame: {len(branch)} rows, closed={int((branch.status==1).sum())}")

# BFS spanning tree on the integer bus IDs
root = bus_id[src_bus]
print(f"root (bus_id of src): {root}")
adj2 = {}
for idx in branch.index:
    if branch.at[idx,'status'] != 1: continue
    fb = int(branch.at[idx,'from_bus'])
    tb = int(branch.at[idx,'to_bus'])
    adj2.setdefault(fb,[]).append((tb,idx))
    adj2.setdefault(tb,[]).append((fb,idx))
print(f"adj2 keys range: {min(adj2)}..{max(adj2)}  "
      f"root in adj2: {root in adj2}")
tree = set(); visited2 = set(); q2 = deque([root])
while q2:
    u = q2.popleft()
    if u in visited2: continue
    visited2.add(u)
    for (w,bidx) in adj2.get(u,[]):
        if w not in visited2 and bidx not in tree:
            tree.add(bidx); q2.append(w)
print(f"BFS: visited={len(visited2)} buses, tree={len(tree)} branches")
off_tree = [idx for idx in branch.index
            if branch.at[idx,'status']==1 and idx not in tree]
print(f"off-tree closed branches: {len(off_tree)}  indices: {off_tree}")
