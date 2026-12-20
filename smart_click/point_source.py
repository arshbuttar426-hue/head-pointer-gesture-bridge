from __future__ import annotations

from typing import Tuple

import Quartz


class HeadPointerPoint:
    """Reads the single point produced by macOS Head Pointer."""

    def read(self) -> Tuple[float, float]:
        event = Quartz.CGEventCreate(None)
        point = Quartz.CGEventGetLocation(event)
        return float(point.x), float(point.y)


class FixedPoint:
    def __init__(self, x: float = 0.0, y: float = 0.0):
        self.x = x
        self.y = y

    def read(self) -> Tuple[float, float]:
        return self.x, self.y


class TrackedPoint:
    """The pointer position that the bridge itself drove last."""

    def __init__(self, x: float = 0.0, y: float = 0.0):
        self.x = x
        self.y = y

    def set(self, x: float, y: float) -> None:
        self.x = x
        self.y = y

    def read(self) -> Tuple[float, float]:
        return self.x, self.y
