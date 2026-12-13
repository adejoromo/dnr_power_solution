"""ALG 16: frozen evaluation suite and append-only best-config archive.

Training-time statistics measure the last policy, not the best one ever
found. The frozen suite is fixed (networks, profiles, seeds, never trained
on) with four axes: in-distribution, out-of-distribution, transfer, and
reference comparison. The archive is append-only keyed by gap-to-reference,
and the final answer is always read from the archive, never from a training
curve (Concept C17).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_PATH = ROOT / "reports" / "best_config_archive.jsonl"
EVAL_LOG_PATH = ROOT / "reports" / "eval_log.jsonl"


# ---------------------------------------------------------------- frozen suite definition

FROZEN_SUITE = {
    "in_distribution": [
        {"network": "ieee33", "profile_scale": 1.00, "seed": 0},
        {"network": "ieee33", "profile_scale": 0.75, "seed": 1},
        {"network": "ieee33", "profile_scale": 1.25, "seed": 2},
    ],
    "out_of_distribution": [
        {"network": "ieee33", "profile_scale": 0.50, "seed": 10},
        {"network": "ieee33", "profile_scale": 1.50, "seed": 11},
    ],
    "transfer": [
        # ieee69: 69 buses, K=5, official Baran-Wu feeder data
        # (low reconfiguration headroom - a size/transfer probe, not a
        # quality benchmark; the 33-bus carries the quality claim)
        {"network": "ieee69", "profile_scale": 1.00, "seed": 20},
        {"network": "ieee69", "profile_scale": 0.75, "seed": 21},
    ],
    "reference": [
        {"network": "ieee33", "profile_scale": 1.00, "seed": 42},
    ],
}


def build_reference_map(env_factory, budget: int = 2000,
                        networks: tuple = ("ieee33", "ieee69")) -> dict:
    """SA reference losses per network - the honest yardstick (C20).

    Cached on disk (reports/reference_map.json) keyed by network, so the
    expensive SA only runs once per network.
    """
    import json as _json
    from dnr.audit.heuristic_ref import branch_exchange_sa
    from dnr.schema.loops import find_fundamental_loops

    cache_path = EVAL_LOG_PATH.parent / "reference_map.json"
    cache: dict = {}
    if cache_path.exists():
        try:
            cache = _json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    map_: dict[str, float] = {}
    dirty = False
    for net in networks:
        if net in cache:
            map_[f"{net}:1.0"] = cache[net]
            continue
        try:
            env = env_factory(net, 1.0, 0)
            g = env.g0
            loops = find_fundamental_loops(g)
            res = branch_exchange_sa(g, loops, budget=budget, seed=0)
            cache[net] = res.P_loss_kw
            dirty = True
            map_[f"{net}:1.0"] = res.P_loss_kw
        except Exception:
            continue

    if dirty:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(_json.dumps(cache, indent=2), encoding="utf-8")

    # scaled scenarios reuse the scale-1.0 reference proportionally
    out = dict(map_)
    for k, v in map_.items():
        net = k.split(":")[0]
        for sc in (0.5, 0.75, 1.25, 1.5):
            out[f"{net}:{sc}"] = v * sc
    return out


@dataclass
class EvalResult:
    axis: str
    network: str
    profile_scale: float
    seed: int
    P_loss_kw: float
    v_min: float
    band_fraction: float
    switch_ops: int
    gap_to_reference: float | None
    wall_s: float
    policy_version: int
    timestamp: float = field(default_factory=time.time)


@dataclass
class ArchiveEntry:
    scenario_key: str           # "network:scale:seed"
    P_loss_kw: float
    gap_to_reference: float
    switch_ops: int
    status: list                # switch state vector
    policy_version: int
    metrics: dict = field(default_factory=dict)
    provenance: str = ""
    timestamp: float = field(default_factory=time.time)


# ---------------------------------------------------------------- suite runner

def run_eval_suite(policy, env_factory, reference_map: dict | None = None,
                   policy_version: int = 0,
                   build_refs: bool = True) -> list[EvalResult]:
    """Run the frozen suite with a greedy policy rollout on each scenario.

    env_factory(network_id, profile_scale, seed) -> GraphDNREnv, already reset.
    reference_map: {scenario_key or 'network:scale' -> reference_loss_kw}.
    When build_refs is True and no map is given, the SA reference is
    computed per network (honest heuristic yardstick, Concept C20).
    """
    if reference_map is None and build_refs:
        reference_map = build_reference_map(env_factory)
    results = []
    for axis, scenarios in FROZEN_SUITE.items():
        for sc in scenarios:
            env = env_factory(sc["network"], sc["profile_scale"], sc["seed"])
            env.reset()
            baseline = env.baseline.P_loss_kw
            t0 = time.perf_counter()
            obs = env.observation()
            ops = 0
            for _ in range(env.max_steps):
                cycles = {t: env._cycle_edges(t) for t in env._open_ties()}
                feasible = env.feasible_actions()
                if not feasible:
                    break
                # re-init head if tie count changed (ALG 22)
                if env.g0.n_ties != policy.K:
                    cm = getattr(env, "coupling_mask", None)
                    policy.reinit_heads(env.g0.n_ties,
                                        new_coupling_mask=cm)
                policy.set_solution(env.sol)
                cm = getattr(env, "coupling_mask", None)
                if cm is not None:
                    policy.set_coupling_mask(cm)
                a, _, _ = policy.act(obs, cycles, feasible, greedy=True)
                r = env.step(a)
                if not r.info.get("invalid"):
                    ops += 1
                obs = r.observation
                if r.done:
                    break
            wall = time.perf_counter() - t0
            # reference lookup: exact scenario key first, then network:scale
            key = f"{sc['network']}:{sc['profile_scale']}:{sc['seed']}"
            ns_key = f"{sc['network']}:{sc['profile_scale']}"
            ref = None
            if reference_map:
                ref = reference_map.get(key) or reference_map.get(ns_key)
            gap = ((env.sol.P_loss_kw - ref) / ref
                   if ref and ref > 0 else None)
            res = EvalResult(
                axis=axis, network=sc["network"],
                profile_scale=sc["profile_scale"], seed=sc["seed"],
                P_loss_kw=env.sol.P_loss_kw, v_min=env.sol.v_min,
                band_fraction=env.sol.band_fraction,
                switch_ops=ops, gap_to_reference=gap,
                wall_s=wall, policy_version=policy_version)
            results.append(res)
            _append_eval_log(res)
    return results


def _append_eval_log(res: EvalResult):
    EVAL_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(EVAL_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(res)) + "\n")


# ---------------------------------------------------------------- archive

def _read_archive() -> list[ArchiveEntry]:
    if not ARCHIVE_PATH.exists():
        return []
    return [ArchiveEntry(**json.loads(l))
            for l in ARCHIVE_PATH.read_text(encoding="utf-8").splitlines()
            if l.strip()]


def archive_update(results: list[EvalResult], status_map: dict,
                   policy_version: int, provenance: str = "") -> list[ArchiveEntry]:
    """Append to the archive when a scenario class gap improves.

    status_map: {scenario_key -> switch status list}
    Returns newly appended entries (empty if nothing improved).
    """
    existing = {e.scenario_key: e for e in _read_archive()}
    new_entries = []
    ARCHIVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    for res in results:
        key = f"{res.network}:{res.profile_scale}:{res.seed}"
        gap = res.gap_to_reference
        if gap is None:
            gap = res.P_loss_kw           # use raw loss if no reference
        prev = existing.get(key)
        if prev is None or gap < prev.gap_to_reference:
            entry = ArchiveEntry(
                scenario_key=key, P_loss_kw=res.P_loss_kw,
                gap_to_reference=gap, switch_ops=res.switch_ops,
                status=status_map.get(key, []),
                policy_version=policy_version,
                metrics={"v_min": res.v_min,
                         "band_fraction": res.band_fraction},
                provenance=provenance)
            with open(ARCHIVE_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(entry)) + "\n")
            new_entries.append(entry)
    return new_entries


def best_in_class(network: str) -> list[ArchiveEntry]:
    """Read the best-ever archived entry per scenario key for a network."""
    all_e = _read_archive()
    per_key: dict[str, ArchiveEntry] = {}
    for e in all_e:
        if network in e.scenario_key:
            if (e.scenario_key not in per_key or
                    e.gap_to_reference < per_key[e.scenario_key].gap_to_reference):
                per_key[e.scenario_key] = e
    return list(per_key.values())


def eval_summary(results: list[EvalResult]) -> dict:
    """Per-axis mean gap (or loss if no reference) + overall headline."""
    by_axis: dict[str, list] = {}
    for r in results:
        g = r.gap_to_reference if r.gap_to_reference is not None else r.P_loss_kw
        by_axis.setdefault(r.axis, []).append(g)
    summary = {ax: float(np.mean(vals)) for ax, vals in by_axis.items()}
    all_vals = [v for vals in by_axis.values() for v in vals]
    summary["overall"] = float(np.mean(all_vals)) if all_vals else 0.0
    return summary
