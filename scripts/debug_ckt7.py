import sys; sys.path.insert(0,'c:/Users/adejo/Pictures/.git/Engr_Friday/dnr_power_solution')
from dnr.io.dss_io import load_dss, _DSSParser
from pathlib import Path
import pandas as pd

master = Path('c:/Users/adejo/Pictures/.git/Engr_Friday/dnr_power_solution/data/raw/epri/EPRITestCircuits/ckt7/Master_ckt7.dss')
p = _DSSParser(master)
codes = p.line_codes()
raw_lines = p.lines(codes)
print(f"Raw lines from parser: {len(raw_lines)}")

# check for bus-name collisions that the dedup misses
from collections import Counter
adj = Counter()
for row in raw_lines:
    pair = (min(row['b1'],row['b2']), max(row['b1'],row['b2']))
    adj[pair] += 1
dupes = {k:v for k,v in adj.items() if v > 1}
print(f"Duplicate bus pairs in raw lines: {len(dupes)}")
for pair, cnt in list(dupes.items())[:10]:
    print(f"  {pair}: {cnt} occurrences")

# now run load_dss and check the converted branch table
tables, meta = load_dss(master)
br = tables.branch
print(f"\nAfter load_dss: {len(br)} branches")
print(f"  closed (status=1): {(br.status==1).sum()}")
print(f"  open ties: {(br.is_tie==1).sum()}")
print(f"  buses: {len(tables.bus)}")
print(f"  N-1 = {len(tables.bus)-1}  closed = {(br.status==1).sum()}")

# look for closed branches not on the spanning tree
from dnr.schema.graph import build_graph_data
from dnr.schema.loops import find_fundamental_loops
from dnr.solvers.base import topological_checks
import numpy as np
g = build_graph_data(tables, meta)
ok, why = topological_checks(g, g.status)
print(f"\ntopological_checks: ok={ok}  reason='{why}'")
