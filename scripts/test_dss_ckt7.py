import sys, shutil, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dnr.io.dss_io import load_dss
import pandas as pd

ROOT   = Path(__file__).resolve().parents[1]
MASTER = ROOT / "data/raw/epri/EPRITestCircuits/ckt7/Master_ckt7.dss"
OUT    = ROOT / "data/dss_ckt7"
if OUT.exists():
    shutil.rmtree(OUT)

t, m = load_dss(MASTER, out_dir=OUT)
br = t.branch
print(f"branches={len(br)}  closed={int((br.status==1).sum())}  "
      f"ties={int((br.is_tie==1).sum())}  buses={len(t.bus)}")
print(f"slack_bus: {m.slack_bus}")
print(f"from_bus range: {br.from_bus.min()}..{br.from_bus.max()}")

# manual BFS to verify logic
adj = {}
for idx in br.index:
    if br.at[idx,'status'] != 1:
        continue
    fb, tb = int(br.at[idx,'from_bus']), int(br.at[idx,'to_bus'])
    adj.setdefault(fb,[]).append((tb,idx))
    adj.setdefault(tb,[]).append((fb,idx))

print(f"adj bus range: {min(adj)}..{max(adj)}  root={m.slack_bus}  "
      f"root_in_adj={m.slack_bus in adj}")

from collections import deque
tree = set(); visited = set(); q = deque([m.slack_bus])
while q:
    u = q.popleft()
    if u in visited: continue
    visited.add(u)
    for (w, bidx) in adj.get(u,[]):
        if w not in visited and bidx not in tree:
            tree.add(bidx); q.append(w)

print(f"BFS: visited {len(visited)} buses, tree branches={len(tree)}")
print(f"off-tree closed: {[idx for idx in br.index if br.at[idx,'status']==1 and idx not in tree][:10]}")
