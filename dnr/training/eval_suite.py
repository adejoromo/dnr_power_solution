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
REFERENCE_CACHE_PATH = ROOT / "reports" / "reference_map.json"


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


# the transfer axis is only a transfer probe if its networks were never trained on
from dnr.training.curriculum import HELD_OUT_NETWORKS  # noqa: E402

assert {sc["network"] for sc in FROZEN_SUITE["transfer"]} <= HELD_OUT_NETWORKS, \
    "transfer axis must use held-out networks"


def suite_networks(suite: dict | None = None) -> tuple:
    """Networks a suite touches, in first-seen order."""
    suite = suite or FROZEN_SUITE
    seen: dict[str, None] = {}
    for scenarios in suite.values():
        for sc in scenarios:
            seen.setdefault(sc["network"], None)
    return tuple(seen)


def build_reference_map(env_factory, budget: int = 2000,
                        networks: tuple | None = None,
                        suite: dict | None = None) -> dict:
    """Reference losses per network: near-exact for small systems, SA for large.

    For networks with n_buses <= SIZE_THRESHOLD (100), uses exhaustive
    depth-2 enumeration via milp_reference (gap_label='near-exact'); falls
    back to SA for larger networks (gap_label='heuristic'). Both are honest
    per Concept C19/C20.

    Cached on disk (reports/reference_map.json) keyed by network + scale +
    solver_version + budget so a stale value from a different solver or budget
    can never be reused.
    """
    import json as _json
    from dnr.audit.heuristic_ref import branch_exchange_sa
    from dnr.audit.milp_ref import milp_reference, SIZE_THRESHOLD
    from dnr.schema.loops import find_fundamental_loops
    from dnr.solvers.bfs_balanced import SOLVER_VERSION

    suite = suite or FROZEN_SUITE
    networks = networks or suite_networks(suite)
    cache_path = REFERENCE_CACHE_PATH
    # Cache key includes solver version + budget so stale entries are
    # automatically invalidated when either changes.
    ref_version = f"enum-b{budget}-{SOLVER_VERSION}"
    cache: dict = {}
    if cache_path.exists():
        try:
            cache = _json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    scales = sorted({
        float(sc["profile_scale"])
        for scenarios in suite.values()
        for sc in scenarios
    })
    map_: dict[str, float] = {}
    dirty = False
    for net in networks:
        for scale in scales:
            key = f"{ref_version}:{net}:{float(scale)}"
            if key in cache:
                map_[f"{net}:{float(scale)}"] = cache[key]
                continue

            env = env_factory(net, scale, 0)
            g = env.g

            # Try the near-exact enumeration reference first (ALG 17).
            # It is affordable for n_buses <= SIZE_THRESHOLD and correct.
            if g.n_buses <= SIZE_THRESHOLD:
                ref = milp_reference(g, profile_scale=scale)
                if ref.gap_label != "refused" and ref.P_loss_kw < float("inf"):
                    cache[key] = ref.P_loss_kw
                    dirty = True
                    map_[f"{net}:{float(scale)}"] = ref.P_loss_kw
                    continue
                # refused or failed — fall through to SA

            # SA reference for large networks or fallback (ALG 18)
            loops = find_fundamental_loops(g)
            res = branch_exchange_sa(g, loops, budget=budget, seed=0)
            cache[key] = res.P_loss_kw
            dirty = True
            map_[f"{net}:{float(scale)}"] = res.P_loss_kw

    if dirty:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(_json.dumps(cache, indent=2), encoding="utf-8")

    return map_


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
    status: list = field(default_factory=list)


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
                   build_refs: bool = True,
                   suite: dict | None = None,
                   log_path: Path | None = None) -> list[EvalResult]:
    """Run the frozen suite with a greedy policy rollout on each scenario.

    env_factory(network_id, profile_scale, seed) -> GraphDNREnv, already reset.
    reference_map: {scenario_key or 'network:scale' -> reference_loss_kw}.
    When build_refs is True and no map is given, the SA reference is
    computed per network (honest heuristic yardstick, Concept C20).
    """
    if reference_map is None and build_refs:
        reference_map = build_reference_map(env_factory, suite=suite)
    suite = suite or FROZEN_SUITE
    results = []
    for axis, scenarios in suite.items():
        for sc in scenarios:
            env = env_factory(sc["network"], sc["profile_scale"], sc["seed"])
            env.reset()
            baseline = env.baseline.P_loss_kw
            t0 = time.perf_counter()
            obs = env.observation()
            ops = 0
            for _ in range(env.max_steps):
                cycles = {t: env._cycle_edges(t) for t in env._open_branches()}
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
                wall_s=wall, policy_version=policy_version,
                status=env.status.tolist())
            results.append(res)
            _append_eval_log(res, log_path)
    return results


def _append_eval_log(res: EvalResult, path: Path | None = None):
    path = Path(path) if path else EVAL_LOG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(res)) + "\n")


# ---------------------------------------------------------------- archive

def _read_archive(path: Path | None = None) -> list[ArchiveEntry]:
    path = Path(path) if path else ARCHIVE_PATH
    if not path.exists():
        return []
    return [ArchiveEntry(**json.loads(l))
            for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip()]


def archive_update(results: list[EvalResult], status_map: dict,
                   policy_version: int, provenance: str = "",
                   path: Path | None = None) -> list[ArchiveEntry]:
    """Append to the archive when a scenario class gap improves.

    status_map: {scenario_key -> switch status list}
    Returns newly appended entries (empty if nothing improved).
    Results without a reference gap are not archived: the archive ranks by
    gap-to-reference only, and a raw kW value in that field would mix units.
    """
    path = Path(path) if path else ARCHIVE_PATH
    existing = {e.scenario_key: e for e in _read_archive(path)}
    new_entries = []
    path.parent.mkdir(parents=True, exist_ok=True)
    for res in results:
        key = f"{res.network}:{res.profile_scale}:{res.seed}"
        gap = res.gap_to_reference
        if gap is None:
            continue
        prev = existing.get(key)
        if prev is None or gap < prev.gap_to_reference:
            status = status_map.get(key) or res.status
            if not status:
                raise ValueError(f"missing switch configuration for {key}")
            entry = ArchiveEntry(
                scenario_key=key, P_loss_kw=res.P_loss_kw,
                gap_to_reference=gap, switch_ops=res.switch_ops,
                status=status,
                policy_version=policy_version,
                metrics={"v_min": res.v_min,
                         "band_fraction": res.band_fraction},
                provenance=provenance)
            with open(path, "a", encoding="utf-8") as f:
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
