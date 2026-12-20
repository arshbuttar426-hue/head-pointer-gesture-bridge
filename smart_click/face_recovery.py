from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional

from .parallax_math import clamp


@dataclass(frozen=True)
class FaceArea:
    x: float
    y: float
    w: float
    h: float


@dataclass
class FaceCandidate:
    x: float
    y: float
    z: float
    t: float
    start: float
    count: int = 1


@dataclass(frozen=True)
class FacePoint:
    x: float
    y: float
    z: float
    t: float


@dataclass(frozen=True)
class FaceDecision:
    accepted: bool
    restarting: bool = False
    interval_ms: float = 33.0
    phase: str = "follow"


def face_area(points: Optional[Iterable[tuple[float, float]]]) -> FaceArea | None:
    if not points:
        return None
    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]
    left, right = min(xs), max(xs)
    top, bottom = min(ys), max(ys)
    if not (right > left and bottom > top):
        return None
    return FaceArea(
        x=(left + right) / 2.0,
        y=(top + bottom) / 2.0,
        w=right - left,
        h=bottom - top,
    )


class FaceRecovery:
    """Port of index.html onFaceSample / onFaceMiss / faceGuarded.

    The webcam can briefly fit a fist as a face or lose one eye while the head
    turns. This validates measurements before they reach the head filters and
    holds the last rendered point during an outage.
    """

    def __init__(self, scale: float = 1.0, mode: str = "face"):
        self.scale = scale
        self.mode = mode
        self.locked = False
        self.phase = "follow"
        self.raw: FacePoint | None = None
        self.area: FaceArea | None = None
        self.initial: FaceCandidate | None = None
        self.candidate: FaceCandidate | None = None
        self.from_eye: tuple[float, float, float] | None = None
        self.quiet_until_ms = 0.0
        self.interval_ms = 33.0
        self.duration_s = 0.35

    def reset(self) -> None:
        self.phase = "follow"
        self.raw = None
        self.area = None
        self.initial = None
        self.candidate = None
        self.from_eye = None
        self.quiet_until_ms = 0.0
        self.interval_ms = 33.0

    def stale_after_ms(self, stereo_live: bool = False) -> float:
        return max(245.0 if stereo_live else 130.0, 3.1 * self.interval_ms)

    def guarded(self, now_ms: float, stereo_calibrating: bool = False) -> bool:
        if stereo_calibrating:
            return True
        return (
            self.mode == "face"
            and self.locked
            and (self.phase != "follow" or now_ms < self.quiet_until_ms)
        )

    def on_face_miss(
        self,
        now_ms: float,
        eye: tuple[float, float, float] | None = None,
    ) -> None:
        self.initial = None
        if not self.locked or self.mode != "face":
            return
        if self.phase != "hold":
            self.from_eye = eye
            self.phase = "hold"
            self.duration_s = 0.35
        self.candidate = None

    def submit(
        self,
        x: float,
        y: float,
        z: float,
        t_ms: float,
        points: Optional[Iterable[tuple[float, float]]] = None,
        palm_over_face: bool = False,
        stereo_live: bool = False,
    ) -> FaceDecision:
        if not all(math.isfinite(value) for value in (x, y, z, t_ms)) or z <= 0:
            self.on_face_miss(t_ms)
            return FaceDecision(False, phase=self.phase)

        if self.mode != "face":
            self.raw = FacePoint(x, y, z, t_ms)
            self.locked = True
            return FaceDecision(True, phase=self.phase)

        area = face_area(points)
        gap = t_ms - (self.raw.t if self.raw else t_ms)
        jump = self._jump(x, y, z)

        if not self.locked:
            if palm_over_face:
                self.initial = None
                return FaceDecision(False, phase=self.phase)
            candidate = self.initial
            if (
                candidate is None
                or t_ms - candidate.t > 245
                or self._distance(x, y, z, candidate)
                > (0.022 + 0.0012 * min(70.0, t_ms - candidate.t)) * self.scale
            ):
                self.initial = FaceCandidate(x, y, z, t_ms, t_ms)
                return FaceDecision(False, phase=self.phase)
            if t_ms <= candidate.t:
                return FaceDecision(False, phase=self.phase)
            candidate.x, candidate.y, candidate.z, candidate.t = x, y, z, t_ms
            candidate.count += 1
            if candidate.count < 3 or t_ms - candidate.start < 32:
                return FaceDecision(False, phase=self.phase)
            self.reset()

        if self.raw and t_ms <= self.raw.t:
            return FaceDecision(False, phase=self.phase)
        # The JS port checks the new area and the previous area here. The
        # caller supplies one flag for both, so this is a single test.
        if self.locked and palm_over_face:
            self.on_face_miss(t_ms)
            return FaceDecision(False, phase=self.phase)

        if self._warped(area, z, t_ms):
            self.on_face_miss(t_ms)
        if (
            self.phase != "hold"
            and self.raw
            and (
                gap > self.stale_after_ms(stereo_live)
                or jump
                > (0.017 + 0.00135 * min(43.0, gap)) * self.scale
            )
        ):
            self.on_face_miss(t_ms)

        restarting = False
        settled_interval = 0.0
        if self.phase == "hold":
            candidate = self.candidate
            if (
                candidate is None
                or t_ms - candidate.t
                > max(220.0, self.stale_after_ms(stereo_live))
                or self._distance(x, y, z, candidate)
                > (0.012 + 0.00088 * min(60.0, t_ms - candidate.t)) * self.scale
            ):
                self.candidate = FaceCandidate(x, y, z, t_ms, t_ms)
                return FaceDecision(False, phase=self.phase)
            if t_ms <= candidate.t:
                return FaceDecision(False, phase=self.phase)
            candidate.count += 1
            candidate.x, candidate.y, candidate.z, candidate.t = x, y, z, t_ms
            if candidate.count < 3 or t_ms - candidate.start < 32:
                return FaceDecision(False, phase=self.phase)
            settled_interval = (t_ms - candidate.start) / (candidate.count - 1)
            self.interval_ms = clamp(
                settled_interval, 12.0, 145.0 if stereo_live else 115.0
            )
            self.phase = "return"
            self.candidate = None
            restarting = True

        if not restarting and self.raw and 4.0 < gap < 180.0:
            self.interval_ms += 0.12 * (gap - self.interval_ms)
        self.raw = FacePoint(x, y, z, t_ms)
        self.area = area
        self.locked = True
        if restarting:
            self.duration_s = self._return_duration()
        return FaceDecision(
            True,
            restarting=restarting,
            interval_ms=self.interval_ms,
            phase=self.phase,
        )

    def _distance(self, x: float, y: float, z: float, point) -> float:
        return math.hypot(x - point.x, y - point.y, (z - point.z) * 0.72)

    def _jump(self, x: float, y: float, z: float) -> float:
        if self.raw is None:
            return 0.0
        return self._distance(x, y, z, self.raw)

    def _warped(self, area: FaceArea | None, z: float, t_ms: float) -> bool:
        old_area, old_raw = self.area, self.raw
        if not (area and old_area and old_raw):
            return False
        scale = self.scale
        one_sided = (
            z < old_raw.z - 0.015 * scale
            and area.w > 1.055 * old_area.w
            and abs(2 * abs(area.x - old_area.x) - (area.w - old_area.w))
            < 0.023 * old_area.w
        )
        warped = (
            abs(z - old_raw.z) > 0.009 * scale
            and abs(area.w / max(old_area.w, 1e-6) - 1) > 0.043
            and (
                one_sided
                or abs((area.w * z) / (max(old_area.w, 1e-6) * old_raw.z) - 1)
                > 0.031
            )
        )
        del t_ms
        return warped

    def _return_duration(self) -> float:
        target = (
            self.raw.x if self.raw else 0.0,
            self.raw.y if self.raw else 0.0,
            self.raw.z if self.raw else 0.6,
        )
        return self._return_duration_from(target)

    def _return_duration_from(self, target: tuple[float, float, float]) -> float:
        if self.from_eye is None:
            return 0.35
        distance = math.dist(self.from_eye, target)
        return clamp(0.24 + 1.23 * distance, 0.26, 0.64)
