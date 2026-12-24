"""ALG 15: dataset curriculum schedule with promotion by frozen mini-eval.

A dataset is not a table of samples but a definition of the environment
(Concept C14): network topology + load profile + recording window. The
curriculum is a schedule over environments, starting from small synthetic
networks and adding benchmarks, then recorded uploads. Promotion between
stages is gated by a frozen mini-evaluation score, not a fixed step count,
so progress is measured and reversible. Difficulty knobs inside each stage
(load jitter, tighter band margin, switch cost sweep) vary the reward
landscape without changing the physics contracts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Stage:
    name: str
    networks: list[str]              # network ids available at this stage
    profile_scales: list[float] = field(default_factory=lambda: [1.0])
    load_jitter: float = 0.0         # uniform noise on profile scale
    band_margin: float = 0.0         # extra tightening on the band (not used yet)
    switch_cost: float = 0.01        # c_switch
    promotion_threshold: float = 0.05  # gap-to-reference to promote


# Networks the frozen evaluation uses as unseen transfer targets (ALG 16).
# They must never appear in a training stage: a transfer score on a network
# the policy trained on is not a transfer score.
# The sets come from the dataset catalogue (configs/datasets.yaml), so adding
# a network there joins the training pool or the held-out set by its role.
def _catalog_names(role: str, fallback: tuple) -> list[str]:
    from dnr.io.registry import get_catalog
    names = get_catalog().names(role)
    return names or list(fallback)


HELD_OUT_NETWORKS = frozenset(_catalog_names("heldout", ("ieee69",)))
TRAIN_NETWORKS = _catalog_names("train", ("ieee33",))

# built-in stage ladder (Concept C14 / ALG 15). Training networks only;
# held-out networks are excluded (checked below).
DEFAULT_STAGES = [
    Stage("S1_synthetic",   networks=list(TRAIN_NETWORKS),
          profile_scales=[0.5, 0.75, 1.0], load_jitter=0.05,
          promotion_threshold=0.08),
    Stage("S2_benchmarks",  networks=list(TRAIN_NETWORKS),
          profile_scales=[0.75, 1.0, 1.25], load_jitter=0.1,
          promotion_threshold=0.06),
    Stage("S3_larger",      networks=list(TRAIN_NETWORKS),
          profile_scales=[0.5, 0.75, 1.0, 1.25, 1.5], load_jitter=0.15,
          switch_cost=0.02, promotion_threshold=0.05),
    Stage("S4_recorded",    networks=list(TRAIN_NETWORKS),
          profile_scales=[1.0], load_jitter=0.2, switch_cost=0.02,
          promotion_threshold=0.04),
    Stage("S5_full_pool",   networks=list(TRAIN_NETWORKS),
          profile_scales=[0.5, 0.75, 1.0, 1.25, 1.5], load_jitter=0.2,
          switch_cost=0.02, promotion_threshold=0.03),
]

for _st in DEFAULT_STAGES:
    _leaked = HELD_OUT_NETWORKS.intersection(_st.networks)
    if _leaked:
        raise ValueError(f"stage {_st.name} trains on held-out {sorted(_leaked)}")


@dataclass
class Scenario:
    network_id: str
    profile_scale: float
    seed: int
    switch_cost: float = 0.01


class Curriculum:
    """Wraps the stage ladder; call next_scenario() per episode reset."""

    def __init__(self, stages: list[Stage] | None = None,
                 mini_eval_fn: Callable | None = None,
                 rng_seed: int = 0):
        self.stages = stages or DEFAULT_STAGES
        self.stage_idx = 0
        self._mini_eval_fn = mini_eval_fn  # (stage) -> float gap
        self._rng = np.random.default_rng(rng_seed)
        self._episode = 0
        self._last_proxy: float | None = None

    @property
    def current_stage(self) -> Stage:
        return self.stages[self.stage_idx]

    def next_scenario(self) -> Scenario:
        st = self.current_stage
        net = self._rng.choice(st.networks)
        base = self._rng.choice(st.profile_scales)
        jitter = self._rng.uniform(-st.load_jitter, st.load_jitter)
        scale = float(np.clip(base + jitter, 0.3, 2.0))
        seed = int(self._rng.integers(0, 2 ** 31))
        self._episode += 1
        return Scenario(network_id=net, profile_scale=scale,
                        seed=seed, switch_cost=st.switch_cost)

    def try_promote(self, gap: float) -> bool:
        """Promote to the next stage if gap <= threshold.

        Returns True if a promotion happened.
        """
        self._last_proxy = gap
        st = self.current_stage
        if gap <= st.promotion_threshold and self.stage_idx < len(self.stages) - 1:
            self.stage_idx += 1
            return True
        return False

    def status(self) -> dict:
        return {
            "stage": self.current_stage.name,
            "stage_idx": self.stage_idx,
            "episode": self._episode,
            "last_proxy": self._last_proxy,
        }
