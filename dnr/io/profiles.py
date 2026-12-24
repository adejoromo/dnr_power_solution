"""Load profile scaling for scenario fuel (ALG 7, Concept C14).

Profiles provide a time-varying multiplier applied to base loads so the
curriculum can present the same network topology under different demand
conditions without changing the physics contracts. Each profile implements
``at(hour) -> float``.

The simplest use:
    scale = FlatProfile(1.0).at(0)        # always 1.0
    scale = SinusoidalProfile().at(18)    # peak evening load
    scale = random_scale(rng)             # uniform draw for curriculum jitter
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- profiles

class FlatProfile:
    """Constant scale — baseline, used for all standard benchmark runs."""

    def __init__(self, scale: float = 1.0):
        self.scale = float(scale)

    def at(self, hour: float = 0.0) -> float:  # noqa: ARG002
        return self.scale


class SinusoidalProfile:
    """Daily sinusoidal load: peak at hour 18, trough at hour 06.

    Models the typical residential demand curve where evening (18:00) is peak
    and early morning (06:00) is trough.
    """

    def __init__(self, mean: float = 1.0, amplitude: float = 0.2):
        self.mean = float(mean)
        self.amplitude = float(amplitude)

    def at(self, hour: float) -> float:
        # phase: peak at hour 18 -> phase shift of (18-6)=12 h = pi
        return self.mean + self.amplitude * np.sin(2 * np.pi * (hour - 6.0) / 24.0)


class StepProfile:
    """Piecewise constant profile from a list of (hour, scale) pairs.

    Example:
        p = StepProfile([(0, 0.6), (7, 1.0), (18, 1.3), (22, 0.8)])
    """

    def __init__(self, steps: list[tuple[float, float]]):
        if not steps:
            raise ValueError("StepProfile requires at least one (hour, scale) pair")
        self.steps = sorted(steps, key=lambda x: x[0])

    def at(self, hour: float) -> float:
        scale = self.steps[0][1]
        for h, s in self.steps:
            if hour >= h:
                scale = s
        return float(scale)


class RecordedProfile:
    """Profile from a list of (hour, scale) time-series values (recordings).

    Linearly interpolates between recorded points.
    """

    def __init__(self, times: list[float], scales: list[float]):
        if len(times) != len(scales) or len(times) < 2:
            raise ValueError("RecordedProfile needs at least 2 (time, scale) pairs")
        self.times = np.array(times, dtype=np.float64)
        self.scales = np.array(scales, dtype=np.float64)

    def at(self, hour: float) -> float:
        return float(np.interp(hour, self.times, self.scales,
                               left=self.scales[0], right=self.scales[-1]))


# ---------------------------------------------------------------- utilities

def random_scale(rng: np.random.Generator,
                 low: float = 0.5, high: float = 1.5) -> float:
    """Draw a uniform random load scale (for curriculum jitter, ALG 15)."""
    return float(rng.uniform(low, high))


def jitter(base_scale: float, noise: float,
           rng: np.random.Generator) -> float:
    """Return base_scale + Uniform(-noise, +noise), clamped to [0.3, 2.0]."""
    return float(np.clip(base_scale + rng.uniform(-noise, noise), 0.3, 2.0))


# ---------------------------------------------------------------- default

DEFAULT_PROFILE = FlatProfile(1.0)
