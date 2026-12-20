from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable, Optional

from .config import Settings
from .face_recovery import FaceDecision, FaceRecovery
from .level_stabilizer import LevelStabilizer
from .parallax_math import EyePoint, EyeVelocity, OneEuro, clamp, smoothstep, smootherstep


@dataclass
class EyeSample:
    x: float
    y: float
    z: float
    timestamp: float
    confidence: float = 1.0
    points: Optional[Iterable[tuple[float, float]]] = None


class EyeTracker:
    """Ports the full head-tracking layer from parallax/index.html.

    One Euro filtering, velocity extrapolation, horizon stabilization,
    validated face locking, and hold/return recovery on face loss.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        d_cutoff = settings.one_euro_d_cutoff
        self.fx = OneEuro(settings.one_euro_min_cutoff, settings.one_euro_beta, d_cutoff)
        self.fy = OneEuro(settings.one_euro_min_cutoff, settings.one_euro_beta, d_cutoff)
        self.fz = OneEuro(
            settings.one_euro_min_cutoff_z, settings.one_euro_beta_z, d_cutoff
        )
        self.pos = EyePoint.default()
        self.vel = EyeVelocity()
        self.eye = EyePoint.default()
        self.bias_x = 0.0
        self.bias_y = 0.0
        self.level = LevelStabilizer(
            scale=settings.tracking_scale,
            height_mode=settings.height_mode,
        )
        self.recovery = FaceRecovery(scale=settings.tracking_scale)
        self.last_seen = -1e9
        self.last_sample_t = 0.0
        self.recovery_elapsed = 0.0
        self.recovery_from = EyePoint.default()
        self.locked = False

    def add_sample(
        self,
        sample: EyeSample,
        points: Optional[Iterable[tuple[float, float]]] = None,
        palm_over_face: bool = False,
    ) -> FaceDecision:
        t_ms = sample.timestamp * 1000.0
        decision = self.recovery.submit(
            sample.x,
            sample.y,
            sample.z,
            t_ms,
            sample.points if points is None else points,
            palm_over_face=palm_over_face,
        )
        if not decision.accepted:
            return decision

        x = sample.x
        y = sample.y
        z = max(0.18, sample.z)
        y = self.level.level_y(
            y, z, t_ms, locked=self.locked, restarting=decision.restarting
        )

        if decision.restarting:
            self.fx.reset()
            self.fy.reset()
            self.fz.reset()
            self.vel = EyeVelocity()

        nx = self.fx.filter(x, sample.timestamp)
        ny = self.fy.filter(y, sample.timestamp)
        nz = self.fz.filter(z, sample.timestamp)

        dt = sample.timestamp - self.last_sample_t
        if not decision.restarting and 0.0 < dt < 0.25:
            alpha = OneEuro.alpha(dt, 4.0)
            self.vel.x += alpha * ((nx - self.pos.x) / dt - self.vel.x)
            self.vel.y += alpha * ((ny - self.pos.y) / dt - self.vel.y)
            self.vel.z += alpha * ((nz - self.pos.z) / dt - self.vel.z)
        self.pos = EyePoint(nx, ny, nz)
        self.last_sample_t = sample.timestamp
        self.last_seen = sample.timestamp
        self.locked = True
        if decision.restarting:
            self.recovery.duration_s = self._return_duration()
        return decision

    def _return_duration(self) -> float:
        target = self.pos.as_tuple()
        return self.recovery._return_duration_from(target)

    def on_face_miss(self, now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else now
        self.recovery.on_face_miss(now * 1000.0, eye=self.eye.as_tuple())
        self.recovery_from = EyePoint(self.eye.x, self.eye.y, self.eye.z)
        self.vel = EyeVelocity()

    def recenter(self) -> None:
        self.bias_x = self.pos.x
        self.bias_y = self.pos.y
        self.level.reset()

    def update(self, now: Optional[float] = None, dt: float = 1.0 / 60.0) -> EyePoint:
        now = time.monotonic() if now is None else now
        now_ms = now * 1000.0
        phase = self.recovery.phase

        if phase == "hold":
            if now_ms >= self.recovery.quiet_until_ms:
                self.recovery.phase = "return"
                self.recovery_elapsed = 0.0
                phase = "return"
            else:
                return self.recovery_from

        if phase == "return":
            self.recovery_elapsed += clamp(dt, 0.0, 0.035)
            blend = smootherstep(self.recovery_elapsed, 0.0, self.recovery.duration_s)
            if self.recovery_elapsed >= self.recovery.duration_s:
                self.recovery.phase = "follow"
                self.recovery.quiet_until_ms = now_ms + 110.0
        else:
            blend = 1.0

        since_seen = now - self.last_seen
        lead = (
            clamp(
                now - self.last_sample_t + self.settings.predict_ms / 1000.0,
                0.0,
                0.12,
            )
            * (1.0 - smoothstep(since_seen, 0.065, 0.170))
        )
        tx = self.pos.x + self.vel.x * lead - self.bias_x
        ty = self.pos.y + self.vel.y * lead - self.bias_y
        tz = self.pos.z + self.vel.z * lead * 0.5

        if blend < 1.0:
            tx = self.recovery_from.x + (tx - self.recovery_from.x) * blend
            ty = self.recovery_from.y + (ty - self.recovery_from.y) * blend
            tz = self.recovery_from.z + (tz - self.recovery_from.z) * blend

        tau = self.settings.eye_tau
        alpha = 1.0 - (0.0 if tau <= 0 else pow(2.718281828, -dt / tau))
        self.eye.x += (tx - self.eye.x) * alpha
        self.eye.y += (ty - self.eye.y) * alpha
        self.eye.z += (tz - self.eye.z) * alpha
        self.eye.z = max(0.18 * self.settings.tracking_scale, self.eye.z)
        self.recovery_from = EyePoint(self.eye.x, self.eye.y, self.eye.z)
        return self.eye
