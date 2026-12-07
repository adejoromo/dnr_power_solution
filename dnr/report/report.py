"""Before/after report builder with gap labels and action sequence (ALG 20 output).

The report is the single user-visible artifact of the whole system. It
combines before/after physics metrics, the action sequence, the audit gap
label (exact or heuristic), attribution stats, and the complexity profile
into one JSON-serialisable object that the API and UI render.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class PhysicsSnapshot:
    """Power-flow metrics at one configuration."""
    P_loss_kw: float = 0.0
    v_min: float = 0.0
    v_max: float = 0.0
    band_fraction: float = 0.0
    switch_ops: int = 0

    def as_dict(self) -> dict:
        return {
            "P_loss_kw":    round(self.P_loss_kw, 3),
            "v_min":        round(self.v_min, 5),
            "v_max":        round(self.v_max, 5),
            "band_fraction": round(self.band_fraction, 4),
            "switch_ops":   self.switch_ops,
        }


@dataclass
class ActionRecord:
    step: int
    describe: str              # human-readable: "close tie bus_A-bus_B, open branch bus_C-bus_D"
    tie_edge: int
    open_edge: int
    P_loss_kw_after: float
    reward: float


@dataclass
class Report:
    """Full deployment report (ALG 20 artifact)."""
    job_id: str
    network: str
    mode: str                            # zero_shot | fine_tune
    before: PhysicsSnapshot = field(default_factory=PhysicsSnapshot)
    after: PhysicsSnapshot  = field(default_factory=PhysicsSnapshot)
    actions: list[ActionRecord]         = field(default_factory=list)
    gap: float | None                   = None   # (after - ref) / ref
    gap_label: str                      = ""     # exact | heuristic | refused | none
    ref_loss_kw: float | None           = None
    attribution: dict                   = field(default_factory=dict)
    complexity: dict                    = field(default_factory=dict)
    no_op: bool                         = False
    head_reinit: bool                   = False
    tier_reached: int                   = 1
    wall_s: float                       = 0.0
    voltage_profile: dict               = field(default_factory=dict)
    metric_cards: list                  = field(default_factory=list)
    network_graph: dict                 = field(default_factory=dict)
    timestamp: float                    = field(default_factory=time.time)

    # ---- derived convenience
    @property
    def loss_reduction_pct(self) -> float:
        if self.before.P_loss_kw <= 0:
            return 0.0
        return 100.0 * (self.before.P_loss_kw - self.after.P_loss_kw) / self.before.P_loss_kw

    def as_dict(self) -> dict:
        d = {
            "job_id":     self.job_id,
            "network":    self.network,
            "mode":       self.mode,
            "before":     self.before.as_dict(),
            "after":      self.after.as_dict(),
            "loss_reduction_pct": round(self.loss_reduction_pct, 3),
            "actions":    [
                {
                    "step":          a.step,
                    "describe":      a.describe,
                    "tie_edge":      a.tie_edge,
                    "open_edge":     a.open_edge,
                    "P_loss_kw_after": round(float(a.P_loss_kw_after), 3),
                    "reward":        round(float(a.reward), 5),
                }
                for a in self.actions
            ],
            "gap":        (round(self.gap, 6) if self.gap is not None else None),
            "gap_label":  self.gap_label,
            "ref_loss_kw": self.ref_loss_kw,
            "attribution": self.attribution,
            "complexity":  self.complexity,
            "no_op":       self.no_op,
            "head_reinit": self.head_reinit,
            "tier_reached": self.tier_reached,
            "wall_s":      round(self.wall_s, 3),
            "voltage_profile": getattr(self, "voltage_profile", {}),
            "metric_cards":    getattr(self, "metric_cards", []),
            "network_graph":   getattr(self, "network_graph", {}),
            "timestamp":   self.timestamp,
        }
        return d


def build_report(job_id: str, network: str, mode: str,
                 before_sol, after_sol, actions: list[ActionRecord],
                 audit_result, complexity: dict,
                 head_reinit: bool, tier: int, wall_s: float,
                 g=None, attribution: dict | None = None) -> Report:
    """Assemble the Report from all layer outputs.

    before_sol / after_sol : Solution objects from the solver
    audit_result           : ReferenceResult from the audit layer
    """
    before = PhysicsSnapshot(
        P_loss_kw=before_sol.P_loss_kw,
        v_min=before_sol.v_min,
        v_max=before_sol.v_max,
        band_fraction=before_sol.band_fraction,
        switch_ops=0)
    after = PhysicsSnapshot(
        P_loss_kw=after_sol.P_loss_kw,
        v_min=after_sol.v_min,
        v_max=after_sol.v_max,
        band_fraction=after_sol.band_fraction,
        switch_ops=len(actions))
    no_op = (len(actions) == 0)
    gap, gap_label, ref_loss = None, "none", None
    if audit_result is not None:
        ref_loss = audit_result.P_loss_kw
        gap_label = audit_result.gap_label
        if ref_loss and ref_loss > 0:
            gap = (after_sol.P_loss_kw - ref_loss) / ref_loss

    return Report(
        job_id=job_id,
        network=network,
        mode=mode,
        before=before,
        after=after,
        actions=actions,
        gap=gap,
        gap_label=gap_label,
        ref_loss_kw=ref_loss,
        attribution=attribution or {},
        complexity=complexity,
        no_op=no_op,
        head_reinit=head_reinit,
        tier_reached=tier,
        wall_s=wall_s)
