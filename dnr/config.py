"""One run configuration, read by every entry point.

Before this existed the reward weights, step limits and band were repeated in
cli.py, scripts/train_full.py, the ablation runner and the service. A run is
now described once (a YAML file under configs/runs/, or an arm file under
configs/arms/ merged over the defaults) and ``make_env_factory`` builds every
environment from it, so training, evaluation and ablation cannot drift apart.

Unknown keys are rejected: a misspelt ``w_vmim`` must fail, not silently fall
back to the default.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, fields, is_dataclass
from pathlib import Path

import yaml

from dnr.schema.contract import V_BAND

ROOT = Path(__file__).resolve().parents[1]


class ConfigError(ValueError):
    pass


@dataclass
class RewardCfg:
    w_loss: float = 1.0
    w_vmin: float = 5.0
    w_band: float = 0.5
    c_switch: float = 0.01


@dataclass
class EnvCfg:
    max_steps: int = 10
    patience: int = 3
    band: tuple = V_BAND
    reward: RewardCfg = field(default_factory=RewardCfg)


@dataclass
class PolicyCfg:
    encoder: str = "gnn"            # gnn | flat
    head: str = "loop_gate_moe"     # loop_gate_moe | dense
    d_model: int = 32
    n_layers: int = 2


@dataclass
class TrainCfg:
    iterations: int = 100
    steps_per_iter: int = 20
    lr: float = 1e-3
    epochs: int = 3
    eval_every: int = 20
    log_every: int = 10
    bc_warmstart: bool = True


@dataclass
class RefCfg:
    budget: int = 2000              # evaluations per reference search


@dataclass
class RunConfig:
    name: str = "run"
    dataset: str = "ieee33"         # catalogue name used to size the policy (K)
    seeds: list = field(default_factory=lambda: [0])
    out_dir: str = "runs"
    env: EnvCfg = field(default_factory=EnvCfg)
    policy: PolicyCfg = field(default_factory=PolicyCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    reference: RefCfg = field(default_factory=RefCfg)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["env"]["band"] = list(d["env"]["band"])
        return d

    @classmethod
    def from_dict(cls, raw: dict) -> "RunConfig":
        return _build(cls, raw or {}, "run")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RunConfig":
        p = Path(path)
        if not p.exists():
            raise ConfigError(f"run config not found: {p}")
        return cls.from_dict(yaml.safe_load(p.read_text(encoding="utf-8-sig")))

    @classmethod
    def from_arm(cls, arm: str, **overrides) -> "RunConfig":
        """An ablation arm file (configs/arms/<arm>.yaml) as a RunConfig."""
        p = ROOT / "configs" / "arms" / f"{arm}.yaml"
        if not p.exists():
            raise ConfigError(f"arm config not found: {p}")
        a = yaml.safe_load(p.read_text(encoding="utf-8-sig")) or {}
        raw = {"name": arm,
               "policy": {"encoder": a.get("encoder", "gnn"),
                          "head": a.get("policy_head", "dense"),
                          "d_model": a.get("d_model", 32),
                          "n_layers": a.get("n_layers", 2)},
               "train": {"bc_warmstart": bool(a.get("bc_warmstart", False))},
               "env": {"reward": a.get("reward_weights", {})},
               "seeds": (a.get("budget") or {}).get("seeds", [0])}
        for k, v in overrides.items():
            raw[k] = v
        return cls.from_dict(raw)


def _build(cls, raw: dict, where: str):
    """dict -> dataclass tree, rejecting unknown keys."""
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: expected a mapping, got {type(raw).__name__}")
    known = {f.name: f for f in fields(cls)}
    unknown = set(raw) - set(known)
    if unknown:
        raise ConfigError(f"{where}: unknown keys {sorted(unknown)} "
                          f"(valid: {sorted(known)})")
    kw = {}
    for k, v in raw.items():
        ftype = known[k].type
        sub = {"RewardCfg": RewardCfg, "EnvCfg": EnvCfg, "PolicyCfg": PolicyCfg,
               "TrainCfg": TrainCfg, "RefCfg": RefCfg}.get(ftype if isinstance(ftype, str) else "")
        kw[k] = _build(sub, v, f"{where}.{k}") if sub else v
    cfg = cls(**kw)
    if isinstance(cfg, EnvCfg):
        cfg.band = tuple(cfg.band)
        if len(cfg.band) != 2 or not cfg.band[0] < cfg.band[1]:
            raise ConfigError(f"{where}.band must be (low, high) with low < high")
    return cfg


# ---------------------------------------------------------------- env factory

def make_env_factory(cfg: RunConfig, catalog=None):
    """(network, profile_scale, seed) -> a reset GraphDNREnv, built from cfg.

    Networks come from the dataset catalogue; the band and reward weights
    come from the run config. Graphs are loaded once per (network) and each
    environment gets its own copy of the mutable arrays.
    """
    from dnr.env.graph_env import GraphDNREnv, RewardWeights
    from dnr.io.registry import get_catalog
    from dnr.solvers.bfs_balanced import BFSSweepSolver

    catalog = catalog or get_catalog()
    cache: dict = {}
    band = tuple(cfg.env.band)

    def factory(network_id: str, profile_scale: float, seed: int):
        if network_id not in cache:
            cache[network_id] = catalog.graph(network_id, band=band)
        e = GraphDNREnv(cache[network_id], BFSSweepSolver(),
                        weights=RewardWeights(**asdict(cfg.env.reward)),
                        max_steps=cfg.env.max_steps, patience=cfg.env.patience,
                        profile_scale=profile_scale, seed=seed)
        e.reset()
        return e

    return factory
