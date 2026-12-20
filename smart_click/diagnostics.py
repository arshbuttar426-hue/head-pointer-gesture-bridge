from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RateMeter:
    """Port of the rolling rate accounting in parallax drawHud()."""

    window_ms: float = 1000.0
    count: int = 0
    start_ms: float | None = None
    value: float = 0.0

    def tick(self, now_ms: float, amount: int = 1) -> None:
        if self.start_ms is None:
            self.start_ms = now_ms
        self.count += amount
        elapsed = now_ms - self.start_ms
        if elapsed >= self.window_ms:
            self.value = self.count * 1000.0 / max(elapsed, 1.0)
            self.count = 0
            self.start_ms = now_ms

    def reset(self) -> None:
        self.count = 0
        self.start_ms = None
        self.value = 0.0


@dataclass
class Diagnostics:
    fps: RateMeter = field(default_factory=RateMeter)
    camera_hz: RateMeter = field(default_factory=RateMeter)
    face_hz: RateMeter = field(default_factory=RateMeter)
    infer_ms: float = 0.0
    samples: int = 0
    frames: int = 0

    def frame(
        self,
        now_ms: float,
        camera_frame: bool = False,
        face_found: bool = False,
        inference_ms: float | None = None,
    ) -> None:
        self.frames += 1
        self.fps.tick(now_ms)
        if camera_frame:
            self.camera_hz.tick(now_ms)
        if face_found:
            self.face_hz.tick(now_ms)
            self.samples += 1
        if inference_ms is not None:
            smoothing = 0.1
            self.infer_ms += (inference_ms - self.infer_ms) * smoothing

    def summary(self) -> str:
        return (
            f"fps={self.fps.value:.1f} cam={self.camera_hz.value:.1f} "
            f"face={self.face_hz.value:.1f} infer={self.infer_ms:.1f}ms "
            f"frames={self.frames} samples={self.samples}"
        )
