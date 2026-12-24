"""ALG 23: complexity registry, measured profiling and solution-effort records.

Purpose: document the cost of arriving at a reconfiguration - compute speed,
memory usage and search efficiency - per method (policy, MILP, SA, beam, DQN
arms), so the ablation study can compare efficiency, not just quality.

All records go to append-only JSONL logs under reports/ with a hardware
signature, so any claim about speed or efficiency is reproducible.
"""
from __future__ import annotations

import json
import os
import platform
import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = ROOT / "reports"
LOG_PATH = REPORTS_DIR / "complexity_log.jsonl"       # per-op measurements
EFFORT_LOG_PATH = REPORTS_DIR / "solution_effort.jsonl"  # cost-to-configuration
COST_LOG_PATH = REPORTS_DIR / "cost_ledger.jsonl"     # per-arm training cost

# Energy model for the proxy estimate (documented assumption, editable).
# Typical TDP per physical core / mid-range GPU board power.
CPU_W_PER_CORE = 15.0
GPU_W = 250.0

# ---------------------------------------------------------------- registry
# op -> (Big-O expression, dominant exponent for slope fits)
REGISTRY: dict[str, tuple[str, float | None]] = {
    "validate":          ("O(N + E)", 1.0),
    "build_graph":       ("O(N + E)", 1.0),
    "find_loops":        ("O(N + E)", 1.0),
    "solve":             ("O(sweeps * E)", 1.0),
    "topological_check": ("O(E * alpha(N))", 1.0),
    "zero_shot_step":    ("O(L*(N+E)) + O(K * path_len)", 1.0),
    "policy_forward":    ("O(L*(N+E) + K * d^2)", 1.0),
    "ppo_update":        ("O(batch * epochs * (N+E))", 1.0),
    "train_epoch":       ("O(steps * (solve + policy_forward))", 1.0),
    "beam_search":       ("O(b * depth * solve)", 1.0),
    "milp_ref":          ("exponential worst case (isolated offline)", None),
    "sa_ref":            ("O(budget * solve)", 1.0),
    "attribution":       ("O(steps * backward)", 1.0),
    "report_build":      ("O(N + E)", 1.0),
}


def hardware_signature() -> dict:
    """Stable description of the machine a measurement was taken on."""
    sig = {
        "machine": platform.node(),
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
        "cores": os.cpu_count(),
    }
    try:
        import torch
        sig["torch"] = torch.__version__
        sig["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            sig["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        sig["torch"] = None
    return sig


# ---------------------------------------------------------------- records


@dataclass
class OperationCost:
    """One measured operation on one problem size."""
    op: str
    n_nodes: int
    n_edges: int
    predicted: str
    measured_ms: float                     # median over repeats
    repeats: int
    extra: dict = field(default_factory=dict)
    hw: dict = field(default_factory=hardware_signature)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass
class SolutionEffort:
    """Cost of ARRIVING at a reconfiguration, per method, per network.

    The ablation comparison record: the same network is solved by each method
    (trained policy, MILP reference, simulated annealing, beam search, DQN
    arms), and each records compute speed, memory usage and search effort,
    together with the quality of the configuration reached. Efficiency =
    quality per unit of cost (derived in efficiency()).
    """
    method: str                            # policy | milp | sa | beam | dqn | r0
    network: str
    n_nodes: int
    n_edges: int
    n_ties: int
    arm: str = ""                          # ablation arm when applicable (A1..B2)

    # quality of the configuration reached
    P_loss_kw: float = 0.0
    loss_reduction_pct: float = 0.0        # vs the uploaded baseline
    v_min_pu: float = 0.0
    band_fraction: float = 0.0
    switch_ops: int = 0
    gap_to_best: float | None = None       # vs exact reference (0 = optimal)

    # compute speed
    wall_time_s: float = 0.0
    decision_latency_ms: float = 0.0       # median per switching decision

    # search effort
    configs_evaluated: int = 0             # switch configurations power-flow-solved
    solver_calls: int = 0
    decisions: int = 0

    # memory
    peak_mem_mb: float = 0.0                # process peak (RSS)
    peak_py_alloc_mb: float = 0.0           # python allocation peak (tracemalloc)

    # energy proxy (documented assumption, not a wall measurement)
    cpu_seconds: float = 0.0
    gpu_seconds: float = 0.0
    est_energy_wh: float = 0.0

    hw: dict = field(default_factory=hardware_signature)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def estimate_energy(self) -> float:
        """Wh proxy: cpu_seconds * cores * CPU_W_PER_CORE + gpu_s * GPU_W, /3600."""
        self.est_energy_wh = (self.cpu_seconds * (os.cpu_count() or 1) * CPU_W_PER_CORE
                               + self.gpu_seconds * GPU_W) / 3600.0
        return self.est_energy_wh

    def efficiency(self) -> dict:
        """Derived efficiency: quality of the configuration per unit of cost."""
        out = {}
        if self.wall_time_s > 0:
            out["reduction_per_second"] = round(
                self.loss_reduction_pct / self.wall_time_s, 4)
        if self.solver_calls > 0:
            out["reduction_per_k_calls"] = round(
                self.loss_reduction_pct / self.solver_calls * 1000, 4)
        if self.wall_time_s > 0 and self.gap_to_best is not None:
            out["gap_closed_per_min"] = round(
                max(0.0, 1.0 - self.gap_to_best) * 60.0 / self.wall_time_s, 4)
        if self.est_energy_wh > 0:
            out["reduction_per_wh"] = round(
                self.loss_reduction_pct / self.est_energy_wh, 4)
        return out


@dataclass
class AblationCost:
    """Training-side cost of one ablation arm run (ALG 28 budget bookkeeping)."""
    arm: str
    seed: int
    env_steps: int = 0
    solver_calls: int = 0
    ppo_updates: int = 0
    policy_forwards: int = 0
    parameters: int = 0
    train_wall_s: float = 0.0
    gpu_seconds: float = 0.0
    est_energy_wh: float = 0.0
    peak_mem_mb: float = 0.0
    eval_wall_s: float = 0.0
    gap_to_reference: float | None = None
    extra: dict = field(default_factory=dict)
    hw: dict = field(default_factory=hardware_signature)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def cost_per_quality(self) -> float | None:
        """Train wall-seconds per percentage point of gap-to-reference."""
        if self.gap_to_reference is None or self.gap_to_reference <= 0:
            return None
        return self.train_wall_s / (100.0 * self.gap_to_reference)

    def estimate_energy(self) -> float:
        """Wh proxy: cpu_seconds * cores * CPU_W_PER_CORE + gpu_s * GPU_W, /3600."""
        self.est_energy_wh = (self.train_wall_s * (os.cpu_count() or 1) * CPU_W_PER_CORE
                               + self.gpu_seconds * GPU_W) / 3600.0
        return self.est_energy_wh


# ---------------------------------------------------------------- ledger


def _append(path: Path, record: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")
    return path


def profile_op(op: str, n_nodes: int, n_edges: int, fn: Callable,
               repeats: int = 5, extra: dict | None = None) -> OperationCost:
    """Time fn() `repeats` times; record the median into the log."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    rec = OperationCost(op=op, n_nodes=n_nodes, n_edges=n_edges,
                        predicted=REGISTRY.get(op, ("?", None))[0],
                        measured_ms=statistics.median(times),
                        repeats=repeats, extra=extra or {})
    _append(LOG_PATH, asdict(rec))
    return rec


def record_solution_effort(effort: SolutionEffort) -> Path:
    rec = asdict(effort)
    rec["efficiency"] = effort.efficiency()
    return _append(EFFORT_LOG_PATH, rec)


def record_ablation_cost(cost: AblationCost) -> Path:
    return _append(COST_LOG_PATH, asdict(cost))


def read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line.strip()]


def effort_comparison_table(network: str | None = None) -> list[dict]:
    """Per-method cost/quality table for one network (or all networks).

    The table the ablation report renders: each row is a method, columns are
    wall time, solver calls, peak memory, energy estimate, quality (loss
    reduction, gap) and the derived efficiency ratios.
    """
    rows = [r for r in read_log(EFFORT_LOG_PATH)
            if network is None or r["network"] == network]
    out = []
    for r in rows:
        out.append({
            "method": r["method"], "arm": r["arm"], "network": r["network"],
            "N": r["n_nodes"], "K": r["n_ties"],
            "wall_s": round(r["wall_time_s"], 4),
            "solver_calls": r["solver_calls"],
            "configs_evaluated": r["configs_evaluated"],
            "decision_ms": round(r["decision_latency_ms"], 3),
            "peak_mem_mb": round(r["peak_mem_mb"], 1),
            "est_wh": round(r["est_energy_wh"], 4),
            "loss_reduction_pct": round(r["loss_reduction_pct"], 3),
            "gap_to_best": (round(r["gap_to_best"], 5)
                             if r["gap_to_best"] is not None else None),
            "efficiency": r.get("efficiency", {}),
        })
    return out


def fit_scaling_slope(op: str, log: list[dict] | None = None) -> float | None:
    """Least-squares slope of log(measured_ms) vs log(n_nodes) for one op.

    A slope near 1 confirms predicted linear growth; 2 means quadratic
    drift and a scaling bug (Concept C23).
    """
    import math
    rows = [r for r in (log if log is not None else read_log(LOG_PATH))
            if r["op"] == op and r["n_nodes"] > 0 and r["measured_ms"] > 0]
    if len({r["n_nodes"] for r in rows}) < 2:
        return None
    xs = [math.log(r["n_nodes"]) for r in rows]
    ys = [math.log(r["measured_ms"]) for r in rows]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    denom = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom if denom else None


# ---------------------------------------------------------------- measurement helpers


class EffortRecorder:
    """Context manager capturing wall time, solver calls and peak memory
    while a method searches for its configuration.

    Usage (in the tier ladder, the reference solvers and the arm runner):

        with EffortRecorder("sa", "ieee33", g) as rec:
            config = branch_exchange_sa(g, budget=budget)
            rec.note_quality(sol)
        record_solution_effort(rec.finish())
    """

    def __init__(self, method: str, network: str, graph, arm: str = ""):
        self.method = method
        self.network = network
        self.arm = arm
        self.n_nodes = graph.n_buses
        self.n_edges = graph.n_edges
        self.n_ties = graph.n_ties
        self._t0 = None
        self._decision_times: list[float] = []
        self.peak_mem_mb = 0.0
        self.peak_py_alloc_mb = 0.0

    def __enter__(self):
        import tracemalloc
        tracemalloc.start()
        COUNTERS.reset()
        self._t0 = time.perf_counter()
        return self

    def time_decision(self, fn: Callable):
        """Wrap one switching decision; records its latency."""
        t0 = time.perf_counter()
        out = fn()
        self._decision_times.append((time.perf_counter() - t0) * 1000.0)
        return out

    def note_quality(self, sol, baseline_loss_kw: float, gap_to_best=None):
        """Fill quality fields from the final Solution (solver output)."""
        self.P_loss_kw = getattr(sol, "P_loss_kw", 0.0)
        if baseline_loss_kw:
            self.loss_reduction_pct = 100.0 * (baseline_loss_kw - self.P_loss_kw) / baseline_loss_kw
        self.v_min_pu = getattr(sol, "v_min", 0.0)
        self.band_fraction = getattr(sol, "band_fraction", 0.0)
        self.gap_to_best = gap_to_best

    def __exit__(self, *exc):
        import tracemalloc
        self.wall_time_s = time.perf_counter() - self._t0
        snap = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.peak_py_alloc_mb = snap[1] / 1e6
        try:  # process RSS peak (Windows-safe via psutil if installed)
            import psutil
            self.peak_mem_mb = psutil.Process().memory_info().rss / 1e6
        except ImportError:
            self.peak_mem_mb = 0.0
        counters = COUNTERS.snapshot()
        self.solver_calls = counters["solver_calls"]
        return False

    def finish(self) -> SolutionEffort:
        counters = COUNTERS.snapshot()
        eff = SolutionEffort(
            method=self.method, network=self.network,
            n_nodes=self.n_nodes, n_edges=self.n_edges, n_ties=self.n_ties,
            arm=self.arm,
            wall_time_s=self.wall_time_s,
            decision_latency_ms=(statistics.median(self._decision_times)
                                 if self._decision_times else 0.0),
            solver_calls=counters["solver_calls"],
            decisions=len(self._decision_times),
            peak_mem_mb=self.peak_mem_mb,
            peak_py_alloc_mb=self.peak_py_alloc_mb,
            cpu_seconds=self.wall_time_s,
            P_loss_kw=getattr(self, "P_loss_kw", 0.0),
            loss_reduction_pct=getattr(self, "loss_reduction_pct", 0.0),
            v_min_pu=getattr(self, "v_min_pu", 0.0),
            band_fraction=getattr(self, "band_fraction", 0.0),
            gap_to_best=getattr(self, "gap_to_best", None),
        )
        eff.estimate_energy()
        return eff


# ---------------------------------------------------------------- counters
# Global instrumentation hooks the solver/env/training layers increment.


class Counters:
    """Process-wide operation counters (env steps, solver calls, updates)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.solver_calls = 0
        self.env_steps = 0
        self.ppo_updates = 0
        self.policy_forwards = 0
        self.t_start = time.perf_counter()

    def snapshot(self) -> dict:
        return {
            "solver_calls": self.solver_calls,
            "env_steps": self.env_steps,
            "ppo_updates": self.ppo_updates,
            "policy_forwards": self.policy_forwards,
            "wall_s": time.perf_counter() - self.t_start,
        }


COUNTERS = Counters()
