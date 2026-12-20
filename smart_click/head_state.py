from __future__ import annotations

from dataclasses import dataclass

from .config import Settings
from .events import FrameSignals

EPS = 1e-6

FRONT = "front"
TURN_LEFT = "turn_left"
TURN_RIGHT = "turn_right"
CIRCULAR = "circular"
UNKNOWN = "unknown"


@dataclass(frozen=True)
class HeadStateReading:
    state: str
    left_ratio: float = 0.0
    right_ratio: float = 0.0
    vertical_speed: float = 0.0

    @property
    def turning(self) -> bool:
        return self.state in (TURN_LEFT, TURN_RIGHT)


class HeadStateDetector:
    """Tells front, left turn, right turn and circular head motion apart.

    The nose stays the only pointing signal. Each end of the face outline is
    the ear side: when the head turns, that side compresses toward the nose.
    When both sides stay open and the ear line moves up or down, the move is
    circular (a nod or a roll), not a sideways aim.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.state = UNKNOWN
        self.reading = HeadStateReading(UNKNOWN)
        self._last_mid_y: float | None = None
        self._last_t: float | None = None
        self._speed = 0.0
        self._pending = UNKNOWN
        self._pending_count = 0

    def reset(self) -> None:
        self.state = UNKNOWN
        self.reading = HeadStateReading(UNKNOWN)
        self._last_mid_y = None
        self._last_t = None
        self._speed = 0.0
        self._pending = UNKNOWN
        self._pending_count = 0

    def _settle(self, candidate: str) -> str:
        """Hold a new state for some frames, so one noisy frame cannot flip it."""
        if candidate == self.state:
            self._pending = candidate
            self._pending_count = 0
            return self.state
        if candidate == self._pending:
            self._pending_count += 1
        else:
            self._pending = candidate
            self._pending_count = 1
        if self._pending_count >= self.settings.head_state_hold_frames:
            self.state = candidate
            self._pending_count = 0
        return self.state

    def update(self, signal: FrameSignals) -> HeadStateReading:
        if not (signal.face_found and signal.ears_visible and signal.nose_visible):
            self.reset()
            return self.reading

        width = max(signal.face_width_norm, EPS)
        left_ratio = abs(signal.nose_x - signal.ear_left_x) / width
        right_ratio = abs(signal.nose_x - signal.ear_right_x) / width

        t = signal.timestamp_ms / 1000.0
        mid_y = (signal.ear_left_y + signal.ear_right_y) / 2.0
        if self._last_mid_y is not None and self._last_t is not None:
            dt = t - self._last_t
            if 1e-3 < dt <= 0.2:
                speed = abs(mid_y - self._last_mid_y) / width / dt
                self._speed = speed if self._speed <= 0.0 else 0.6 * self._speed + 0.4 * speed
            elif dt > 0.2:
                # A long gap means the old speed says nothing about now.
                self._speed = 0.0
        self._last_mid_y = mid_y
        self._last_t = t

        # The side that compresses is the side the head turns toward. The
        # neutral bias is removed first, because the nose is not exactly
        # halfway between the outline ends.
        right_compressed = (left_ratio - right_ratio) - self.settings.ear_bias
        if right_compressed > self.settings.ear_asymmetry:
            candidate = TURN_RIGHT
        elif -right_compressed > self.settings.ear_asymmetry:
            candidate = TURN_LEFT
        elif self._speed >= self.settings.ear_vertical_speed:
            candidate = CIRCULAR
        else:
            candidate = FRONT

        self.state = self._settle(candidate)
        self.reading = HeadStateReading(self.state, left_ratio, right_ratio, self._speed)
        return self.reading
