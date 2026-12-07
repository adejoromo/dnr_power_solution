"""ALG 13: persistent replay store with stratified sampling and IS correction.

Transitions from all networks, profiles and policy versions are appended to
one store keyed by (network_id, profile_id). Sampling is stratified across
those keys for diversity, not recency. Importance-sampling weights correct
the off-policy mismatch; the IS exponent beta is annealed from beta0 toward
1 as the store ages (Concept C15). Replay feeds the BC auxiliary loss and
the fine-tune windows of the deployment escape hatch (ALG 20).
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPLAY_PATH = ROOT / "reports" / "replay_store.jsonl"


@dataclass
class ReplayTransition:
    network_id: str
    profile_id: str
    policy_version: int
    node: list          # node_feats as list
    edge: list          # edge_feats as list
    eidx: list          # edge_index as list
    cycles: dict        # {str(tie): [branch indices]}
    feasible: list      # [(tie, open)]
    action_idx: int
    logp: float
    reward: float
    reward_comp: list   # per-objective
    done: bool


class ReplayStore:
    """Append-only experience store across networks, profiles and policy versions."""

    def __init__(self, max_size: int = 20_000, beta0: float = 0.4,
                 path: Path = REPLAY_PATH):
        self.max_size = max_size
        self.beta0 = beta0
        self.path = path
        self._buf: list[ReplayTransition] = []
        self._strata: dict[str, list[int]] = defaultdict(list)
        self._n_added = 0

    def add(self, tr: ReplayTransition) -> None:
        idx = len(self._buf)
        if idx >= self.max_size:
            # evict oldest from its stratum
            oldest_key = min(self._strata, key=lambda k: self._strata[k][0])
            old_idx = self._strata[oldest_key].pop(0)
            self._buf[old_idx] = tr
            idx = old_idx
        else:
            self._buf.append(tr)
        key = f"{tr.network_id}::{tr.profile_id}"
        self._strata[key].append(idx)
        self._n_added += 1

    def add_from_store(self, store, network_id: str, profile_id: str,
                       policy_version: int) -> None:
        """Add transitions from a sampler store to the replay buffer."""
        for t in store:
            self.add(ReplayTransition(
                network_id=network_id, profile_id=profile_id,
                policy_version=policy_version,
                node=t.node.tolist(), edge=t.edge.tolist(),
                eidx=t.eidx.tolist(), cycles={str(k): v for k, v in t.cycles.items()},
                feasible=t.feasible, action_idx=t.action_idx,
                logp=t.logp, reward=t.reward,
                reward_comp=t.reward_comp, done=t.done))

    def sample(self, n: int) -> tuple[list[ReplayTransition], np.ndarray]:
        """Stratified sample of n transitions with IS weights.

        Returns (transitions, weights) where weights are normalized to max=1.
        Beta is annealed from beta0 toward 1 over the life of the store.
        """
        if len(self._buf) == 0:
            return [], np.array([])

        beta = min(1.0, self.beta0 + (1.0 - self.beta0) *
                   self._n_added / max(self.max_size, 1))

        keys = [k for k in self._strata if self._strata[k]]
        n_per = max(1, n // len(keys))
        indices = []
        for k in keys:
            pool = self._strata[k]
            take = min(n_per, len(pool))
            indices.extend(random.sample(pool, take))
        # top up to n from a uniform draw if needed
        while len(indices) < n and len(self._buf) > len(indices):
            extra = random.randint(0, len(self._buf) - 1)
            if extra not in indices:
                indices.append(extra)

        # importance weights: uniform within each stratum -> p_i = 1/|stratum|
        probs = np.array([1.0 / len(self._strata[
            f"{self._buf[i].network_id}::{self._buf[i].profile_id}"])
            for i in indices])
        min_p = probs.min()
        weights = (min_p / probs) ** beta
        weights /= weights.max()  # normalize to max 1
        transitions = [self._buf[i] for i in indices]
        return transitions, weights

    def __len__(self):
        return len(self._buf)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            for tr in self._buf:
                f.write(json.dumps(asdict(tr)) + "\n")

    def load(self) -> None:
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                self.add(ReplayTransition(**d))
