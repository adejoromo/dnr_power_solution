"""ALG 20-21: run_job orchestrator and the four-tier deployment ladder.

run_job is the linear pipeline: validate -> build_graph -> head_reinit ->
solve (tier 1 greedy rollout, tier 2 beam search) -> audit -> report ->
archive. The tier ladder makes deployment claims trustworthy: every config
is solver-verified, every gap is labeled exact or heuristic, and a
no-op (already optimal) is reported as a success with evidence.
"""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from dnr.audit.heuristic_ref import audit_reference
from dnr.audit.attribution import attribution_fingerprint
from dnr.env.graph_env import GraphDNREnv, RewardWeights
from dnr.io.registry import load_network
from dnr.report.plots import metric_cards_data, voltage_profile_data
from dnr.report.profiler import (COUNTERS, EffortRecorder,
                                  record_solution_effort, profile_op)
from dnr.report.report import (ActionRecord, Report, build_report)
from dnr.schema.contract import V_BAND
from dnr.schema.graph import build_graph_data
from dnr.schema.loops import find_fundamental_loops
from dnr.solvers.bfs_balanced import BFSSweepSolver
from dnr.training.eval_suite import archive_update

log = logging.getLogger(__name__)

CHECKPOINTS_DIR = Path(__file__).resolve().parents[2] / "checkpoints"
REPORTS_DIR     = Path(__file__).resolve().parents[2] / "reports"


@dataclass
class JobSpec:
    upload_path: str
    mode: str           = "zero_shot"      # zero_shot | fine_tune
    checkpoint: str     = ""
    band: tuple         = V_BAND
    budget: int         = 100
    seed: int           = 0
    solver_backend: str = "bfs"
    job_id: str         = field(default_factory=lambda: str(uuid.uuid4())[:8])


@dataclass
class JobStatus:
    job_id: str
    status: str         = "queued"         # queued|running|done|failed
    stage: str          = ""
    report: dict | None = None
    reason: str         = ""


# in-process job store (replaced by a queue / db in production)
_jobs: dict[str, JobStatus] = {}


def _update(job_id: str, status: str, stage: str = ""):
    if job_id in _jobs:
        _jobs[job_id].status = status
        _jobs[job_id].stage  = stage


def run_job(spec: JobSpec) -> Report:
    """ALG 20: linear pipeline from upload to report."""
    jid = spec.job_id
    _jobs[jid] = JobStatus(job_id=jid, status="running", stage="validating")
    t_start = time.perf_counter()
    COUNTERS.reset()

    try:
        # S1-S4: validate and build graph
        _update(jid, "running", "validating")
        tables, meta = load_network(spec.upload_path)
        meta.v_band = tuple(spec.band)          # the job's band, not a default

        _update(jid, "running", "building_graph")
        g = build_graph_data(tables, meta)
        loops = find_fundamental_loops(g)
        network_name = Path(spec.upload_path).name

        # S5-S6: environment + baseline
        _update(jid, "running", "baseline_solve")
        solver = BFSSweepSolver()
        env = GraphDNREnv(g, solver,
                          weights=RewardWeights(w_loss=1.0, w_vmin=5.0,
                                                w_band=0.5, c_switch=0.01),
                          max_steps=15, patience=3)
        env.reset()
        before_sol = env.baseline

        # S7: load / init policy
        _update(jid, "running", "loading_policy")
        policy, head_reinit = _load_policy(spec.checkpoint, g.n_ties)

        # S8-S9: tier ladder
        _update(jid, "running", "solving")
        result = solve_with_tier_ladder(env, policy, spec.budget,
                                         spec.seed, g)
        after_sol   = result["sol"]
        actions     = result["actions"]
        tier        = result["tier"]
        no_op       = result["no_op"]

        # S10: audit
        _update(jid, "running", "auditing")
        audit_res = audit_reference(g, tables, loops)

        # attribution (optional, non-blocking)
        attr_summary = {}
        if policy is not None:
            try:
                attr = attribution_fingerprint(policy, env, n_scenarios=2)
                attr_summary = attr.summary()
            except Exception:
                # attribution is optional: the job still completes, but record why
                log.warning("attribution failed for job %s", jid, exc_info=True)

        # S11: complexity profile — measure individual ops and collect
        # hardware + memory info for the compute summary panel (ALG 23).
        import tracemalloc
        from dnr.report.profiler import hardware_signature, REGISTRY

        # measure the three operations the UI shows individually
        t_validate = profile_op("validate", g.n_buses, g.n_edges,
                                lambda: load_network(spec.upload_path), repeats=2)
        t_build = profile_op("build_graph", g.n_buses, g.n_edges,
                             lambda: build_graph_data(tables, meta), repeats=2)
        t_solve = profile_op("solve", g.n_buses, g.n_edges,
                             lambda: solver.solve(g, g.status), repeats=3)

        # estimate peak Python memory via tracemalloc (lightweight snapshot)
        tracemalloc.start()
        _tmp_sol = solver.solve(g, g.status)
        _, _py_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_py_mb = round(_py_peak / 1e6, 3)

        # policy parameter count (0 when running without a checkpoint)
        n_params = (sum(p.numel() for p in policy.parameters())
                    if policy is not None else 0)
        policy_name = type(policy).__name__ if policy is not None else "none"

        wall_now = time.perf_counter() - t_start
        complexity = {
            # topology
            "n_nodes":        g.n_buses,
            "n_edges":        g.n_edges,
            "n_ties":         g.n_ties,
            # solver effort
            "solver_calls":   COUNTERS.solver_calls,
            "env_steps":      COUNTERS.env_steps,
            "ppo_updates":    getattr(COUNTERS, "ppo_updates", 0),
            "configs_evaluated": result.get("evidence", {}).get("steps", 0),
            # timing
            "wall_s":         wall_now,
            "validate_ms":    round(t_validate.measured_ms, 3),
            "build_graph_ms": round(t_build.measured_ms, 3),
            "solve_ms":       round(t_solve.measured_ms, 3),
            # memory
            "peak_py_mb":     peak_py_mb,
            # policy
            "parameters":     n_params,
            "policy":         policy_name,
            "head_reinit":    bool(head_reinit),
            # predicted complexities (from registry)
            "predicted": {
                op: REGISTRY.get(op, ("?", None))[0]
                for op in ("validate", "build_graph", "solve",
                           "zero_shot_step", "beam_search", "sa_ref")
            },
            # hardware
            "hardware":       hardware_signature(),
        }

        # S12: build report and archive
        wall = time.perf_counter() - t_start
        report = build_report(
            job_id=jid, network=network_name, mode=spec.mode,
            before_sol=before_sol, after_sol=after_sol,
            actions=actions, audit_result=audit_res,
            complexity=complexity, head_reinit=head_reinit,
            tier=tier, wall_s=wall, g=g,
            attribution=attr_summary)

        # attach voltage profile, metric cards, and network graph data
        from dnr.report.plots import (voltage_profile_data, metric_cards_data,
                                       network_graph_data)
        report.voltage_profile = voltage_profile_data(
            before_sol, after_sol, g.bus_ids)
        report.metric_cards = metric_cards_data(report)
        report.network_graph = network_graph_data(g, before_sol, after_sol,
                                                   actions, tables)
        report_dict = report.as_dict()
        _jobs[jid].status = "done"
        _jobs[jid].report = report_dict

        # archive best-so-far
        try:
            from dnr.training.eval_suite import EvalResult
            er = EvalResult(axis="deployment",
                            network=network_name,
                            profile_scale=1.0, seed=spec.seed,
                            P_loss_kw=after_sol.P_loss_kw,
                            v_min=after_sol.v_min,
                            band_fraction=after_sol.band_fraction,
                            switch_ops=len(actions),
                            gap_to_reference=report.gap,
                            wall_s=wall,
                            policy_version=0)
            archive_update([er], {f"{network_name}:1.0:{spec.seed}":
                                  env.status.tolist()}, policy_version=0,
                            provenance=f"job_{jid}")
        except Exception:
            # the archive is a side effect of the job, not its result
            log.warning("archive update failed for job %s", jid, exc_info=True)

        return report

    except Exception as e:
        _jobs[jid].status = "failed"
        _jobs[jid].reason = str(e)
        raise


def beam_search(g, solver, policy, baseline_sol, beam_width: int = 4,
                topk: int = 5, max_depth: int = 8,
                base_status=None) -> dict:
    """ALG 21 tier 2: beam search over policy-ranked exchange sequences.

    Every candidate configuration is solver-verified before entering the
    beam. The beam keeps the `beam_width` best partial sequences by loss;
    each expansion takes the policy's top-`topk` actions per beam state.
    `base_status` is the pre-reconfiguration switch state to start from.
    Returns {'sol', 'actions', 'configs_evaluated'}.
    """
    from dnr.env.graph_env import cycle_edges, feasible_pairs, open_branches
    from dnr.solvers.base import topological_checks
    import numpy as np

    if base_status is None:
        base_status = g.status.copy()

    def make_obs(status, sol):
        """Observation view for the policy: V from sol, switch from status."""
        class _Obs:
            pass
        o = _Obs()
        node = g.node_feats.copy()
        if sol is not None and sol.V is not None:
            node[:, 0] = np.abs(sol.V)
        edge = g.edge_feats.copy()
        edge[:, 2] = status
        o.node_feats = node
        o.edge_feats = edge
        o.edge_index = g.edge_index
        o.tie_mask = g.tie_mask          # full tie list: expert slots
        o.n_edges = g.n_edges
        o.n_buses = g.n_buses
        o.bus_pos = g.bus_pos
        o.meta = g.meta
        return o

    def bus_pair(e):
        return (int(g.bus_ids[int(g.edge_index[0, e])]),
                int(g.bus_ids[int(g.edge_index[1, e])]))

    # beam entries: (status, sol, actions)
    beams = [(base_status.copy(), baseline_sol, [])]
    best = (baseline_sol, [])
    evaluated = 0

    for depth in range(max_depth):
        candidates = []
        for (status, sol, actions) in beams:
            ties = open_branches(g, status)
            if not ties:
                continue
            feas = feasible_pairs(g, status)
            if not feas:
                continue
            cycles = {t: cycle_edges(g, status, t) for t in ties}
            obs = make_obs(status, sol)
            if policy is not None:
                policy.set_solution(sol)
                cm = getattr(g, "_coupling_mask_cache", None)
                if cm is not None:
                    policy.set_coupling_mask(cm)
                logits, _, _ = policy.forward(obs, cycles, feas)
                order = np.argsort(-logits.detach().cpu().numpy())
                picks = [feas[i] for i in order[:topk]]
            else:
                # no policy: score by 1-step solver lookahead
                picks = feas
            for a in picks:
                t_e, o_e = int(a[0]), int(a[1])
                if status[t_e] != 0 or status[o_e] != 1:
                    continue
                cand = status.copy()
                cand[t_e] = 1
                cand[o_e] = 0
                ok, _ = topological_checks(g, cand)
                if not ok:
                    continue
                csol = solver.solve(g, cand)
                evaluated += 1
                if not csol.converged:
                    continue
                from dnr.report.report import ActionRecord
                tb = bus_pair(t_e); ob = bus_pair(o_e)
                rec = ActionRecord(
                    step=len(actions) + 1,
                    describe=f"close tie {tb[0]}-{tb[1]}, "
                             f"open branch {ob[0]}-{ob[1]}",
                    tie_edge=t_e, open_edge=o_e,
                    P_loss_kw_after=csol.P_loss_kw, reward=0.0)
                candidates.append((cand, csol, actions + [rec]))
        if not candidates:
            break
        # dedup by switch state, keep best by loss
        seen: dict[bytes, tuple] = {}
        for c in candidates:
            key = c[0].tobytes()
            if key not in seen or c[1].P_loss_kw < seen[key][1].P_loss_kw:
                seen[key] = c
        ranked = sorted(seen.values(), key=lambda c: c[1].P_loss_kw)
        beams = ranked[:beam_width]
        if ranked[0][1].P_loss_kw < best[0].P_loss_kw:
            best = (ranked[0][1], ranked[0][2])
        # stop when the whole beam stopped improving
        if all(c[1].P_loss_kw >= baseline_sol.P_loss_kw for c in beams):
            break
    return {"sol": best[0], "actions": best[1],
            "configs_evaluated": evaluated}


def solve_with_tier_ladder(env, policy, budget: int, seed: int,
                            g) -> dict:
    """ALG 21: verified greedy (tier 1), beam search (tier 2).

    Every candidate configuration is solver-verified before acceptance.
    If the baseline is already optimal the ladder returns a no-op with
    evidence (a no-op is a success, not a failure).
    """
    actions: list[ActionRecord] = []
    from dnr.solvers.base import topological_checks
    base_status = g.status.copy()          # pre-reconfiguration state

    # ----- TIER 1: verified greedy rollout
    obs = env.observation()
    done, step = False, 0
    while not done and step < budget:
        cycles  = {t: env._cycle_edges(t) for t in env._open_branches()}
        feasible = env.feasible_actions()
        if not feasible:
            break
        if policy is not None:
            policy.set_solution(env.sol)
            cm = getattr(env, "coupling_mask", None)
            if cm is not None:
                policy.set_coupling_mask(cm)
            a, _, _ = policy.act(obs, cycles, feasible, greedy=True)
        else:
            # no policy: 1-step greedy over the solver
            best_a, best_r = None, -1e18
            from dnr.solvers.base import topological_checks
            for cand in feasible:
                r = env.step(cand)
                if not r.info.get("invalid") and r.reward > best_r:
                    best_r, best_a = r.reward, cand
                if not r.info.get("invalid"):
                    t_, o_ = cand
                    env.status[t_] = 0; env.status[o_] = 1
                    env.g.status = env.status
                    assert topological_checks(env.g, env.status)[0]
                    env.sol = env.solver.solve(env.g, env.status)
                    env.step_count -= 1
                    env.steps_since_improvement -= 1
            a = best_a
        if a is None:
            break
        result = env.step(a)
        if result.info.get("invalid"):
            break
        t_e, o_e = int(a[0]), int(a[1])
        def _bus_pair(e):
            return (int(g.bus_ids[int(g.edge_index[0, e])]),
                    int(g.bus_ids[int(g.edge_index[1, e])]))
        tb_a, tb_b = _bus_pair(t_e)
        ob_a, ob_b = _bus_pair(o_e)
        actions.append(ActionRecord(
            step=step + 1,
            describe=(f"close tie {tb_a}-{tb_b}, "
                       f"open branch {ob_a}-{ob_b}"),
            tie_edge=t_e, open_edge=o_e,
            P_loss_kw_after=result.info["P_loss_kw"],
            reward=result.reward))
        step += 1
        obs = result.observation
        done = result.done

    # no-op if no improvement was found
    no_op = (len(actions) == 0 or
             env.sol.P_loss_kw >= env.baseline.P_loss_kw - 0.1)

    # ----- keep the solver-verified BEST configuration of the episode
    # (ALG 21 tier 1: the greedy rollout explores; the answer is the best
    # verified state, not the terminal one)
    best = min(env.visited, key=lambda v: v["P_loss_kw"])
    if best["P_loss_kw"] < getattr(env.sol, "P_loss_kw", float("inf")):
        best_idx = env.visited.index(best)
        status = np.array(best["status"], dtype=int)
        env.status = status
        env.g.status = status
        env.sol = env.solver.solve(env.g, status)
        actions = actions[:best_idx]      # only the actions that produced it
        no_op = (best_idx == 0)

    tier = 1

    # ----- TIER 2: beam search over policy-ranked sequences
    # closes the residual gap when tier 1's greedy path misses the optimum
    if policy is not None and not no_op and budget >= 20:
        from dnr.report.profiler import COUNTERS
        bs = beam_search(g, env.solver, policy, env.baseline,
                          beam_width=4, topk=5,
                          max_depth=min(8, budget // 4),
                          base_status=base_status)
        if bs["sol"].P_loss_kw < env.sol.P_loss_kw:
            # rebuild the switch state from the beam's action chain
            st = base_status.copy()
            for rec in bs["actions"]:
                st[rec.tie_edge] = 1
                st[rec.open_edge] = 0
            ok, _ = topological_checks(g, st)
            if ok:
                bs_sol = env.solver.solve(g, st)
                if bs_sol.converged and bs_sol.P_loss_kw < env.sol.P_loss_kw:
                    env.status = st
                    env.g.status = st
                    env.sol = bs_sol
                    actions = bs["actions"]
                    for i, rec in enumerate(actions):
                        rec.step = i + 1
                    tier = 2

    return {"sol": env.sol, "actions": actions, "tier": tier,
            "no_op": no_op,
            "evidence": {"steps": step,
                         "best_visited_kw": best["P_loss_kw"]}}


def _load_policy(checkpoint: str, K: int):
    """Load a checkpoint if one is specified, else return (None, False)."""
    if not checkpoint:
        return None, False
    cp = Path(checkpoint)
    if not cp.exists():
        cp = CHECKPOINTS_DIR / checkpoint
    if not cp.exists():
        # a named checkpoint that is not there is an error, not "no policy":
        # running without it would silently report a different method
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    import torch
    from dnr.models.policy import resolve_device
    from dnr.training.driver import rebuild_policy_from_checkpoint
    state = torch.load(cp, map_location="cpu")
    # DNR_DEVICE selects where the service runs inference (cpu or cuda)
    pol = rebuild_policy_from_checkpoint(state, device=resolve_device())
    reinit = pol.reinit_heads(K)
    return pol, reinit


def enqueue(spec: JobSpec) -> str:
    _jobs[spec.job_id] = JobStatus(job_id=spec.job_id, status="queued")
    return spec.job_id


def get_status(job_id: str) -> JobStatus | None:
    return _jobs.get(job_id)
