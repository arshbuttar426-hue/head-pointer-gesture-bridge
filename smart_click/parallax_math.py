from __future__ import annotations

import math
from dataclasses import dataclass


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def smoothstep(value: float, low: float, high: float) -> float:
    if high == low:
        return 0.0
    t = clamp((value - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smootherstep(value: float, low: float, high: float) -> float:
    if high == low:
        return 0.0
    t = clamp((value - low) / (high - low), 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


class OneEuro:
    """Port of the head-tracking demo's One Euro filter."""

    def __init__(self, min_cutoff: float = 1.3, beta: float = 45.0, d_cutoff: float = 1.5):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.t: float | None = None
        self.x = 0.0
        self.dx = 0.0

    @staticmethod
    def alpha(dt: float, cutoff: float) -> float:
        return 1.0 / (1.0 + 1.0 / (2.0 * math.pi * cutoff * dt))

    def reset(self) -> None:
        self.t = None
        self.x = 0.0
        self.dx = 0.0

    def filter(self, value: float, timestamp: float) -> float:
        if self.t is None:
            self.t = timestamp
            self.x = value
            self.dx = 0.0
            return value
        dt = max(1e-3, timestamp - self.t)
        self.t = timestamp
        raw_dx = (value - self.x) / dt
        self.dx += self.alpha(dt, self.d_cutoff) * (raw_dx - self.dx)
        cutoff = self.min_cutoff + self.beta * abs(self.dx)
        self.x += self.alpha(dt, cutoff) * (value - self.x)
        return self.x


@dataclass
class EyePoint:
    x: float
    y: float
    z: float

    def as_tuple(self) -> tuple[float, float, float]:
        return self.x, self.y, self.z

    @classmethod
    def default(cls) -> "EyePoint":
        return cls(0.0, 0.0, 0.6)


@dataclass
class EyeVelocity:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
