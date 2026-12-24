"""The single training driver: config in, run folder out.

``run_training(cfg, seed)`` is the one place a policy gets trained. The CLI,
the ablation runner and scripts all call it, so they share the same
environment, reward, band, curriculum and evaluation.

A run folder contains everything needed to audit or repeat the run:
  config.yaml      the exact RunConfig
  manifest.json    seed, git commit, solver version, library versions, parity gate
  history.jsonl    one record per training iteration
  eval_log.jsonl   frozen-suite results
  archive.jsonl    best-config archive for this run
  replay.jsonl     replay store for this run
  checkpoint.pt    policy weights + the config needed to rebuild the policy
  result.json      final greedy evaluation against the reference
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from dnr.config import ROOT, RunConfig, make_env_factory
from dnr.io.registry import get_catalog

ARM_HEADS = ("loop_gate_moe", "dense")
ARM_ENCODERS = ("gnn", "flat")


def build_policy(pcfg, K: int, device=None):
    """PolicyCfg -> policy. Unknown encoder/head names are errors."""
    from dnr.models.policy import LoopGateMoE
    if pcfg.encoder not in ARM_ENCODERS:
        raise ValueError(f"encoder {pcfg.encoder!r} is not implemented; use {ARM_ENCODERS}")
    if pcfg.head not in ARM_HEADS:
        raise ValueError(f"policy head {pcfg.head!r} is not implemented; use {ARM_HEADS}")
    return LoopGateMoE(K=K, d=pcfg.d_model, layers=pcfg.n_layers,
                       encoder=pcfg.encoder, gated=(pcfg.head == "loop_gate_moe"),
                       **({"device": device} if device is not None else {}))


def rebuild_policy_from_checkpoint(ckpt: dict, device=None):
    """Checkpoint -> policy, using the config the checkpoint carries."""
    from dnr.config import PolicyCfg
    if "policy_cfg" in ckpt:
        pc = PolicyCfg(**ckpt["policy_cfg"])
    else:                                   # older checkpoint: gated GNN
        pc = PolicyCfg(head="loop_gate_moe", d_model=int(ckpt.get("d", 32)))
    pol = build_policy(pc, int(ckpt["K"]), device)
    pol.load_policy_state(ckpt["policy"])
    return pol


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _new_run_dir(cfg: RunConfig, seed: int) -> Path:
    base = Path(cfg.out_dir)
    base = base if base.is_absolute() else ROOT / base
    stamp = time.strftime("%Y%m%d-%H%M%S")
    d = base / f"{cfg.name}-{stamp}" / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=False)
    return d


@dataclass
class RunResult:
    run_dir: Path
    seed: int
    history: list
    final: dict
    checkpoint: Path


def greedy_rollout(env, policy) -> dict:
    """Greedy episode from the env's current reset state; returns metrics."""
    obs = env.observation()
    ops = 0
    for _ in range(env.max_steps):
        cycles = {t: env._cycle_edges(t) for t in env._open_branches()}
        feasible = env.feasible_actions()
        if not feasible:
            break
        policy.set_solution(env.sol)
        a, _, _ = policy.act(obs, cycles, feasible, greedy=True)
        r = env.step(a)
        if not r.info.get("invalid"):
            ops += 1
        obs = r.observation
        if r.done:
            break
    lo, hi = env.band
    return {"P_loss_kw": float(env.sol.P_loss_kw),
            "baseline_kw": float(env.baseline.P_loss_kw),
            "v_min": float(env.sol.v_min), "v_max": float(env.sol.v_max),
            "in_band": bool(env.sol.v_min >= lo and env.sol.v_max <= hi),
            "switch_ops": ops, "converged": bool(env.sol.converged),
            "status": env.status.tolist()}


def run_training(cfg: RunConfig, seed: int | None = None,
                 run_dir: Path | None = None, parity: str = "if_available",
                 iterations: int | None = None) -> RunResult:
    from dnr.training.train_loop import train_full
    from dnr.training.eval_suite import build_reference_map
    from dnr.training.curriculum import DEFAULT_STAGES
    from dnr.solvers.bfs_balanced import SOLVER_VERSION
    from dnr.solvers.parity import run_parity_gate

    seed = cfg.seeds[0] if seed is None else seed
    run_dir = Path(run_dir) if run_dir else _new_run_dir(cfg, seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")

    catalog = get_catalog()
    factory = make_env_factory(cfg, catalog)
    tables, _ = catalog.load(cfg.dataset)
    env = factory(cfg.dataset, 1.0, 1000 + seed)

    gate = run_parity_gate(tables, env.g0, mode=parity)
    manifest = {"name": cfg.name, "seed": seed, "git_commit": _git_commit(),
                "solver_version": SOLVER_VERSION, "parity_gate": gate,
                "torch": torch.__version__, "python": sys.version.split()[0],
                "dataset": cfg.dataset,
                "datasets": {n: str(catalog.entry(n).resolved_path())
                             for n in catalog.names()},
                "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2),
                                           encoding="utf-8")

    torch.manual_seed(seed)
    policy = build_policy(cfg.policy, env.g0.n_ties)
    t = cfg.train
    history = train_full(
        env, policy, iterations=iterations or t.iterations,
        steps_per_iter=t.steps_per_iter, lr=t.lr, epochs=t.epochs,
        eval_every=t.eval_every, seed=seed, arm=cfg.name, log_every=t.log_every,
        env_factory=factory, bc_warmstart=t.bc_warmstart,
        stages=DEFAULT_STAGES, replay_path=run_dir / "replay.jsonl",
        archive_path=run_dir / "archive.jsonl",
        eval_log_path=run_dir / "eval_log.jsonl",
        reference_budget=cfg.reference.budget)
    with open(run_dir / "history.jsonl", "w", encoding="utf-8") as f:
        for h in history:
            f.write(json.dumps(h, default=str) + "\n")

    ckpt = run_dir / "checkpoint.pt"
    torch.save({"policy": policy.state_dict(), "K": policy.K, "d": policy.d,
                "action_space": "open_branch_exchange",
                "policy_cfg": {"encoder": cfg.policy.encoder, "head": cfg.policy.head,
                               "d_model": cfg.policy.d_model,
                               "n_layers": cfg.policy.n_layers},
                "band": list(cfg.env.band), "config_name": cfg.name,
                "seed": seed}, ckpt)

    # final greedy evaluation at nominal load, against the run's reference
    ev = factory(cfg.dataset, 1.0, 0)
    final = greedy_rollout(ev, policy)
    ref = build_reference_map(factory, budget=cfg.reference.budget).get(f"{cfg.dataset}:1.0")
    final["reference_kw"] = ref
    final["gap_to_reference"] = ((final["P_loss_kw"] - ref) / ref) if ref else None
    (run_dir / "result.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    return RunResult(run_dir, seed, history, final, ckpt)
