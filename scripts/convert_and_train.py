"""Convert usable raw datasets and train the A3 policy on all of them.

This is the single script to run for full training on all available datasets.
It converts the raw data that actually works as single-feeder balanced
networks, adds them to the curriculum, then trains the full pipeline.

What trains:
  ieee33     - pandapower case33bw (already exists)
  cigre_mv_f1 - CIGRE MV feeder 1  (buses 1-6, extracted from pandapower)
  cigre_mv_f2 - CIGRE MV feeder 2  (buses 7-14, extracted from pandapower)
  european_lv_main - largest connected subgraph of the European LV feeder

Usage:
  python scripts/convert_and_train.py
  python scripts/convert_and_train.py --iters 300 --seed 0
"""
from __future__ import annotations
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------- helpers

def _write(name: str, bus: pd.DataFrame, branch: pd.DataFrame,
           base_mva: float, base_kv: float, slack: int) -> Path:
    dest = ROOT / "data" / name
    dest.mkdir(parents=True, exist_ok=True)
    bus.loc[bus["bus_id"] == slack, "type"]  = "slack"
    bus.loc[bus["bus_id"] != slack, "type"]  = "pq"
    bus.to_csv(dest / "bus.csv", index=False)
    branch.to_csv(dest / "branch.csv", index=False)
    pd.DataFrame([{"base_mva": base_mva, "base_kv": base_kv,
                   "slack_bus": slack}]).to_csv(dest / "config.csv", index=False)
    n_ties = int((branch["is_tie"] == 1).sum())
    print(f"  wrote {name}/  ({len(bus)} buses, {len(branch)} branches,"
          f" {n_ties} ties, slack={slack})")
    return dest


def _validate(name: str) -> bool:
    from dnr.io.csv_canonical import validate_and_load
    from dnr.schema.validate import ValidationError
    try:
        validate_and_load(ROOT / "data" / name)
        print(f"  validate OK: {name}")
        return True
    except ValidationError as e:
        print(f"  validate FAIL: {name}: {e}")
        return False


def _add_ties(branch: pd.DataFrame, slack_id: int, n: int = 3) -> pd.DataFrame:
    """Add synthetic tie switches between leaves at similar depth.

    For pure radial trees, every existing branch is a cut edge — opening it
    would island a subtree. The correct approach is to ADD new branches
    (status=0, is_tie=1) connecting leaves from different subtrees. This
    gives the env valid switching actions without disconnecting the network.
    """
    if (branch["is_tie"] == 1).sum() >= 1:
        return branch
    cnt   = Counter(list(branch["from_bus"]) + list(branch["to_bus"]))
    leaves = [b for b, c in cnt.items() if c == 1 and b != slack_id]
    if len(leaves) < 2:
        return branch

    # pick pairs of leaves from different branches touching the slack
    # (heuristic: sort by bus_id, pick alternating)
    leaves_sorted = sorted(leaves)
    pairs_added = 0
    max_bid = int(branch["branch_id"].max())

    # typical mean impedance as tie impedance
    mean_r = float(branch["r_ohm"].mean())
    mean_x = float(branch["x_ohm"].mean())

    used = set()
    for i in range(0, len(leaves_sorted) - 1, 2):
        if pairs_added >= n: break
        b1 = leaves_sorted[i]
        b2 = leaves_sorted[i + 1]
        pair = (min(b1, b2), max(b1, b2))
        if pair in used: continue
        used.add(pair)
        max_bid += 1
        new_row = {
            "branch_id": max_bid,
            "from_bus":  b1, "to_bus": b2,
            "r_ohm":     round(mean_r * 2, 6),
            "x_ohm":     round(mean_x * 2, 6),
            "status":    0, "is_tie": 1,
        }
        branch = pd.concat([branch, pd.DataFrame([new_row])],
                            ignore_index=True)
        pairs_added += 1
    return branch
    return branch


def _bfs_component(start: int, adj: dict) -> set[int]:
    visited, queue = set(), [start]
    while queue:
        u = queue.pop()
        if u in visited: continue
        visited.add(u)
        queue.extend(adj.get(u, set()) - visited)
    return visited


def _pp_feeder(net, feeder_root: int, name: str, base_mva: float,
               n_ties: int = 3) -> bool:
    """Extract the connected component from feeder_root and write it."""
    base_kv = float(net.bus.at[feeder_root, "vn_kv"])
    adj: dict[int, set[int]] = {}
    for _, row in net.line.iterrows():
        a, b = int(row.from_bus), int(row.to_bus)
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    comp = _bfs_component(feeder_root, adj)
    lines = net.line[net.line.from_bus.isin(comp) & net.line.to_bus.isin(comp)]
    if lines.empty:
        print(f"  {name}: no lines in component, skipping"); return False

    bus_list = [feeder_root] + sorted(b for b in comp if b != feeder_root)
    bus_id   = {b: i+1 for i, b in enumerate(bus_list)}

    bus_rows = []
    for pp_idx in bus_list:
        lds = net.load[net.load.bus == pp_idx]
        kw   = float(lds.p_mw.sum()) * 1000.0
        kvar = float(lds.q_mvar.sum()) * 1000.0
        bus_rows.append({"bus_id": bus_id[pp_idx], "type": "pq",
                         "pd_kw": kw, "qd_kvar": kvar,
                         "vmin_pu": 0.95, "vmax_pu": 1.05})
    bus = pd.DataFrame(bus_rows)

    seen: set[tuple] = set()
    br_rows = []
    for lid in sorted(lines.index):
        row   = lines.loc[lid]
        is_in = bool(row.in_service)
        r_ohm = float(row.r_ohm_per_km) * float(row.length_km)
        x_ohm = max(float(row.x_ohm_per_km) * float(row.length_km), 1e-6)
        fb, tb = bus_id[int(row.from_bus)], bus_id[int(row.to_bus)]
        pair = (min(fb, tb), max(fb, tb))
        if pair in seen: continue
        seen.add(pair)
        br_rows.append({"branch_id": len(br_rows)+1,
                        "from_bus": fb, "to_bus": tb,
                        "r_ohm": round(r_ohm, 6), "x_ohm": round(x_ohm, 6),
                        "status": 1 if is_in else 0,
                        "is_tie": 0 if is_in else 1})
    branch = pd.DataFrame(br_rows)
    # drop buses/branches not reachable from feeder_root via closed branches
    from collections import deque as _deque
    adj2: dict[int, list[int]] = {}
    for _, row in branch[branch.status == 1].iterrows():
        f, t = int(row.from_bus), int(row.to_bus)
        adj2.setdefault(f, []).append(t)
        adj2.setdefault(t, []).append(f)
    reachable: set[int] = set()
    q2: _deque = _deque([bus_id[feeder_root]])
    while q2:
        u = q2.popleft()
        if u in reachable: continue
        reachable.add(u)
        q2.extend(adj2.get(u, []))
    bus    = bus[bus["bus_id"].isin(reachable)].reset_index(drop=True)
    branch = branch[branch["from_bus"].isin(reachable) &
                    branch["to_bus"].isin(reachable)].reset_index(drop=True)
    if branch.empty:
        print(f"  {name}: empty after pruning, skipping"); return False

    # add ties AFTER pruning so leaves are within the connected component
    branch = _add_ties(branch, bus_id[feeder_root], n_ties)

    _write(name, bus, branch, base_mva, base_kv, bus_id[feeder_root])
    return _validate(name)


# ---------------------------------------------------------------- converters

def convert_cigre_mv() -> list[str]:
    import pandapower.networks as pn
    print("CIGRE MV (extracting two feeders separately) ...")
    net = pn.create_cigre_network_mv(with_der=False)
    base_mva = 25.0
    # feeder roots are the LV sides of the two 110/20 kV transformers
    roots = [int(tr.lv_bus) for _, tr in net.trafo.iterrows()
             if net.bus.at[int(tr.hv_bus), "vn_kv"] == 110.0]
    names = []
    for i, root in enumerate(roots):
        n = f"cigre_mv_f{i+1}"
        ok = _pp_feeder(net, root, n, base_mva, n_ties=2)
        if ok: names.append(n)
    return names


def convert_cigre_lv() -> list[str]:
    import pandapower.networks as pn
    print("CIGRE LV (extracting feeders separately) ...")
    net = pn.create_cigre_network_lv()
    base_mva = 0.5
    # feeder roots: LV bus of each transformer
    roots = [int(tr.lv_bus) for _, tr in net.trafo.iterrows()]
    names = []
    for i, root in enumerate(roots):
        n = f"cigre_lv_f{i+1}"
        ok = _pp_feeder(net, root, n, base_mva, n_ties=1)
        if ok: names.append(n)
    return names


def convert_european_lv_main() -> list[str]:
    """Extract the largest connected subgraph from the European LV feeder."""
    src = ROOT / "data" / "raw" / "ieee_pes" / \
          "European_LV_Test_Feeder_v2" / "European_LV_CSV"
    if not src.exists():
        print("  European LV: source not found, skipping"); return []
    print("European LV (largest connected component) ...")

    lc_df = pd.read_csv(src / "LineCodes.csv", comment="#")
    lc_df.columns = [c.strip() for c in lc_df.columns]
    lc_map = {}
    for _, row in lc_df.iterrows():
        r = float(row.get("R1", row.get("R", 0.01))) / 1000.0
        x = max(float(row.get("X1", row.get("X", 0.01))), 0.001) / 1000.0
        lc_map[str(row["Name"]).strip()] = (r, x)

    ln_df = pd.read_csv(src / "Lines.csv", comment="#")
    ln_df.columns = [c.strip() for c in ln_df.columns]

    ld_df = pd.read_csv(src / "Loads.csv", comment="#")
    ld_df.columns = [c.strip() for c in ld_df.columns]
    ld_map = {str(row["Bus"]).strip(): (float(row.get("kW", 1.0)),
              float(row.get("kW",1.0))*np.sqrt(max(0,1-float(row.get("PF",0.95))**2))
              /max(float(row.get("PF",0.95)),1e-6))
              for _, row in ld_df.iterrows()}

    # build adjacency and find the largest component
    all_b: list[str] = []
    for _, row in ln_df.iterrows():
        for b in (str(row["Bus1"]).strip(), str(row["Bus2"]).strip()):
            if b not in all_b: all_b.append(b)
    adj: dict[str, set[str]] = {}
    for _, row in ln_df.iterrows():
        b1, b2 = str(row["Bus1"]).strip(), str(row["Bus2"]).strip()
        adj.setdefault(b1, set()).add(b2)
        adj.setdefault(b2, set()).add(b1)

    # find all components
    seen: set[str] = set()
    components: list[set[str]] = []
    for b in all_b:
        if b in seen: continue
        comp = _bfs_component(b, adj)  # type: ignore[arg-type]
        components.append(comp)
        seen |= comp

    # largest
    largest = max(components, key=len)
    root = "1" if "1" in largest else sorted(largest)[0]
    bus_names = [root] + sorted(b for b in largest if b != root)
    bus_id    = {b: i+1 for i, b in enumerate(bus_names)}

    bus_rows = []
    for b, bid in bus_id.items():
        kw, kvar = ld_map.get(b, (0.0, 0.0))
        bus_rows.append({"bus_id": bid, "type": "pq",
                         "pd_kw": round(kw,2), "qd_kvar": round(kvar,2),
                         "vmin_pu": 0.95, "vmax_pu": 1.05})
    bus = pd.DataFrame(bus_rows)

    seen_pairs: set[tuple] = set()
    br_rows = []
    for lid, row in ln_df.iterrows():
        b1 = str(row["Bus1"]).strip(); b2 = str(row["Bus2"]).strip()
        if b1 not in bus_id or b2 not in bus_id: continue
        fb, tb = bus_id[b1], bus_id[b2]
        pair = (min(fb,tb), max(fb,tb))
        if pair in seen_pairs: continue
        seen_pairs.add(pair)
        lc = str(row.get("LineCode","")).strip()
        length = float(row.get("Length", 1.0))
        r_pm, x_pm = lc_map.get(lc, (0.001, 0.001))
        br_rows.append({"branch_id": len(br_rows)+1,
                        "from_bus": fb, "to_bus": tb,
                        "r_ohm": max(r_pm*length, 1e-6),
                        "x_ohm": max(x_pm*length, 1e-6),
                        "status": 1, "is_tie": 0})
    branch = pd.DataFrame(br_rows)
    branch = _add_ties(branch, bus_id[root], n=3)
    _write("european_lv_main", bus, branch, 0.5, 0.416, bus_id[root])
    ok = _validate("european_lv_main")
    return ["european_lv_main"] if ok else []


# ---------------------------------------------------------------- training

def train_on_datasets(dataset_names: list[str], iters: int, seed: int) -> None:
    import torch
    from dnr.env.graph_env import GraphDNREnv, RewardWeights
    from dnr.io.csv_canonical import validate_and_load
    from dnr.models.policy import LoopGateMoE
    from dnr.report.profiler import AblationCost, COUNTERS, record_ablation_cost
    from dnr.schema.graph import build_graph_data
    from dnr.solvers.bfs_balanced import BFSSweepSolver
    from dnr.training.train_loop import train_full
    import time, tracemalloc

    torch.manual_seed(seed)
    weights = RewardWeights(w_loss=2.0, w_vmin=1.0, w_band=0.5, c_switch=0.05)
    solver  = BFSSweepSolver()

    # primary training network: the benchmark with the richest loop structure
    primary = "ieee33" if "ieee33" in dataset_names else dataset_names[0]
    tables, meta = validate_and_load(ROOT / "data" / primary)
    g    = build_graph_data(tables, meta)
    env  = GraphDNREnv(g, solver, weights=weights, max_steps=10, patience=3)
    env.reset()
    K   = g.n_ties
    pol = LoopGateMoE(K=K, d=32)
    print(f"\nPrimary training network: {primary}  "
          f"({len(tables.bus)} buses, K={K}, {g.n_edges} branches)")
    print(f"Other networks for eval diversity: "
          f"{[d for d in dataset_names if d != primary]}")
    print(f"Policy params: {sum(p.numel() for p in pol.parameters())}")

    def ef(network_id: str, profile_scale: float, seed_: int):
        t, m = validate_and_load(ROOT / "data" / network_id)
        g2   = build_graph_data(t, m)
        e    = GraphDNREnv(g2, solver, weights=weights,
                           max_steps=10, patience=3,
                           profile_scale=profile_scale, seed=seed_)
        e.reset()
        return e

    COUNTERS.reset()
    tracemalloc.start()
    t0 = time.perf_counter()
    print(f"\nTraining {iters} iterations on datasets: {dataset_names}\n")
    history = train_full(env, pol, iterations=iters, steps_per_iter=20,
                         lr=1e-3, epochs=3, seed=seed, arm="A3",
                         log_every=10, env_factory=ef)
    train_wall = time.perf_counter() - t0
    _, py_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    counters  = COUNTERS.snapshot()

    # save checkpoint
    ckpt = ROOT / "checkpoints" / "A3_full.pt"
    ckpt.parent.mkdir(exist_ok=True)
    torch.save({"policy": pol.state_dict(), "K": pol.K, "d": pol.encoder.d,
                "datasets": dataset_names, "iters": iters, "seed": seed}, ckpt)
    print(f"\nCheckpoint saved: {ckpt}")

    # summary
    first5 = np.mean([h["mean_rollout_reward"] for h in history[:5]])
    last5  = np.mean([h["mean_rollout_reward"] for h in history[-5:]])
    print(f"Reward first 5 iters: {first5:+.4f}  last 5: {last5:+.4f}")
    print(f"Train wall: {train_wall:.1f} s  "
          f"env steps: {counters['env_steps']}  "
          f"solver calls: {counters['solver_calls']}  "
          f"ppo updates: {counters['ppo_updates']}")
    print(f"Peak memory: {py_peak/1e6:.0f} MB")

    cost = AblationCost(arm="A3", seed=seed,
                        env_steps=counters["env_steps"],
                        solver_calls=counters["solver_calls"],
                        ppo_updates=counters["ppo_updates"],
                        parameters=sum(p.numel() for p in pol.parameters()),
                        train_wall_s=train_wall, peak_mem_mb=py_peak/1e6)
    cost.estimate_energy()
    record_ablation_cost(cost)
    print("Cost ledger updated.")

    # test solve with trained policy (zero-shot on the benchmark)
    print("\nFinal greedy solve on ieee33:")
    env33_t, env33_m = validate_and_load(ROOT / "data" / "ieee33")
    g33  = build_graph_data(env33_t, env33_m)
    env33 = GraphDNREnv(g33, solver, weights=weights, max_steps=15, patience=3)
    env33.reset()
    obs  = env33.observation()

    # ALG 22: re-init head if tie count differs, then a short BC alignment
    # so the fresh experts are not random (the doc's optional alignment step)
    reinit_needed = pol.K != g33.n_ties
    if reinit_needed:
        print(f"  head re-init: K {pol.K} -> {g33.n_ties}; "
              f"running short BC alignment on ieee33...")
        pol.reinit_heads(g33.n_ties)
        from dnr.training.bc_warmstart import (bc_warmstart,
                                                 build_greedy_sequences)
        seqs = build_greedy_sequences(env33, solver, n_episodes=2,
                                       profile_scales=[1.0, 1.0])
        hist = bc_warmstart(pol, env33, seqs, lr=2e-3, max_epochs=5,
                            proxy_patience=2)
        print(f"  BC alignment: {hist['epochs']} epochs, "
              f"final loss {hist['loss'][-1]:.4f}")

    done = False
    while not done:
        cycles  = {t: env33._cycle_edges(t) for t in env33._open_branches()}
        feasible = env33.feasible_actions()
        if not feasible: break
        pol.set_solution(env33.sol)
        a, _, _ = pol.act(obs, cycles, feasible, greedy=True)
        r = env33.step(a)
        obs = r.observation; done = r.done

    # report the BEST configuration visited in the episode (not the last)
    best = min(env33.visited, key=lambda v: v["P_loss_kw"])
    print(f"  baseline: {env33.baseline.P_loss_kw:.2f} kW  "
          f"-> final: {env33.sol.P_loss_kw:.2f} kW  "
          f"(reduction: {100*(env33.baseline.P_loss_kw-env33.sol.P_loss_kw)/env33.baseline.P_loss_kw:.1f}%)")
    print(f"  best visited during episode: {best['P_loss_kw']:.2f} kW  "
          f"({100*(env33.baseline.P_loss_kw-best['P_loss_kw'])/env33.baseline.P_loss_kw:.1f}% reduction)")
    print(f"  known optimum: 139.55 kW | SA reference: 157.3 kW")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Convert raw datasets and train A3")
    ap.add_argument("--iters",   type=int, default=200)
    ap.add_argument("--seed",    type=int, default=0)
    ap.add_argument("--no-train", action="store_true")
    args = ap.parse_args()

    print("="*60)
    print("STEP 1: Convert raw datasets to canonical CSV")
    print("="*60)
    datasets = ["ieee33"]   # always include the base fixture

    names = convert_cigre_mv()
    datasets.extend(names)

    names = convert_cigre_lv()
    datasets.extend(names)

    names = convert_european_lv_main()
    datasets.extend(names)

    print(f"\nAvailable datasets for training: {datasets}")

    if args.no_train:
        print("\n--no-train set, skipping training.")
        return

    print("\n" + "="*60)
    print("STEP 2: Train A3 policy on all converted datasets")
    print("="*60)
    train_on_datasets(datasets, iters=args.iters, seed=args.seed)


if __name__ == "__main__":
    main()
