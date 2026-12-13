"""Physical and structural validation rules (ALG 1 checks).

Every check fails loudly with a precise message naming the offending column
and, where applicable, the nearest alias. A rejected upload with a good
message is a success of this layer; a silently mis-scaled load is its worst
failure mode.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class ValidationError(Exception):
    """Rejection with an actionable message (alias hint included)."""


def require_unique(df: pd.DataFrame, col: str, table: str) -> None:
    dup = df[col][df[col].duplicated()].tolist()
    if dup:
        raise ValidationError(f"{table}: duplicate values in column '{col}': {dup[:10]}")


def check_bus(bus: pd.DataFrame) -> None:
    require_unique(bus, "bus_id", "bus")
    for c in ("pd_kw", "qd_kvar"):
        if (bus[c] < 0).any():
            raise ValidationError(f"bus: negative value in '{c}' at bus "
                                  f"{int(bus.loc[bus[c] < 0, 'bus_id'].iloc[0])}")
    if "vmin_pu" in bus and "vmax_pu" in bus and (bus["vmin_pu"] >= bus["vmax_pu"]).any():
        raise ValidationError("bus: vmin_pu >= vmax_pu for at least one bus")


def check_branch(branch: pd.DataFrame, bus_ids: set) -> None:
    require_unique(branch, "branch_id", "branch")
    # a (from,to) pair may appear twice only as closed feeder + open tie
    # (parallel tie switch, e.g. the 69-bus benchmark's 11-66 tie)
    pair_state: dict[tuple, list] = {}
    for _, row in branch.iterrows():
        pair = (min(int(row["from_bus"]), int(row["to_bus"])),
                max(int(row["from_bus"]), int(row["to_bus"])))
        pair_state.setdefault(pair, []).append(int(row["status"]))
    for pair, states in pair_state.items():
        if len(states) > 1 and sum(states) > 1:
            raise ValidationError(
                f"branch: pair {pair} has more than one closed branch")
        if len(states) > 2:
            raise ValidationError(f"branch: pair {pair} appears more than twice")
    for c in ("from_bus", "to_bus"):
        missing = set(branch[c]) - bus_ids
        if missing:
            raise ValidationError(f"branch: {c} references unknown buses: {sorted(missing)[:10]}")
    for c in ("r_ohm", "x_ohm"):
        if not (branch[c] > 0).all():
            bad = branch.loc[~(branch[c] > 0), "branch_id"].tolist()
            raise ValidationError(f"branch: non-positive {c} on branches {bad[:10]}")
    if not (branch["is_tie"].isin([0, 1]).all() and branch["status"].isin([0, 1]).all()):
        raise ValidationError("branch: status/is_tie must be 0/1")
    if (branch["is_tie"] == 1).sum() < 1:
        raise ValidationError("branch: at least one tie switch (is_tie=1) is required")


def check_slack(bus: pd.DataFrame, config: dict) -> int:
    """Exactly one slack bus, resolvable from the bus table or the config."""
    if "type" in bus:
        slack_rows = bus.index[bus["type"] == "slack"].tolist()
    else:
        slack_rows = []
    cfg_slack = config.get("slack_bus")
    if slack_rows and cfg_slack is not None:
        if int(bus.loc[slack_rows[0], "bus_id"]) != int(cfg_slack):
            raise ValidationError(f"slack mismatch: bus table says "
                                  f"{int(bus.loc[slack_rows[0], 'bus_id'])}, "
                                  f"config says {int(cfg_slack)}")
    if not slack_rows:
        if cfg_slack is None:
            raise ValidationError("no slack bus: neither bus.type='slack' nor "
                                  "config slack_bus is present")
        ids = set(bus["bus_id"])
        if int(cfg_slack) not in ids:
            raise ValidationError(f"config slack_bus {cfg_slack} not in bus table")
        return int(cfg_slack)
    if len(slack_rows) > 1:
        raise ValidationError(f"more than one slack bus: "
                              f"{bus.loc[slack_rows, 'bus_id'].tolist()}")
    return int(bus.loc[slack_rows[0], "bus_id"])


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def check_connectivity(bus_ids, closed_branches) -> None:
    """Closed (status=1) branches must connect every bus to the rest (ALG 1 step 13).

    Islands are reported as a diagnostics list.
    """
    idx = {int(b): i for i, b in enumerate(bus_ids)}
    uf = UnionFind(len(idx))
    for _, row in closed_branches.iterrows():
        uf.union(idx[int(row["from_bus"])], idx[int(row["to_bus"])])
    components = {}
    for b, i in idx.items():
        components.setdefault(uf.find(i), []).append(b)
    if len(components) > 1:
        raise ValidationError(
            "closed branches do not form a connected graph; islands: "
            + "; ".join(f"{sorted(v)[:8]}{'...' if len(v) > 8 else ''}"
                        for v in components.values()))
