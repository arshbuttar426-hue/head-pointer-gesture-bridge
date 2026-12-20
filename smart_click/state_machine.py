from __future__ import annotations

from typing import List

from .config import Settings
from .events import FrameSignals, GestureAction


class GestureStateMachine:
    """Turns per-frame signals into click / double-click actions.

    A blink is only accepted when both eyes are marked visible. That prevents a
    hidden eye from being misread as a deliberate wink or click.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self._closed_streak = 0
        self._mouth_streak = 0
        self._mouth_active = False
        self._last_blink_ms: float | None = None
        self._pending_blink_ms: float | None = None
        self._last_mouth_ms: float | None = None

    def update(self, signal: FrameSignals) -> List[GestureAction]:
        now = signal.timestamp_ms
        actions: List[GestureAction] = []

        self._update_mouth(signal, now, actions)
        self._update_blink(signal, now, actions)
        return actions

    def flush(self, now_ms: float, force: bool = False) -> List[GestureAction]:
        if self._pending_blink_ms is None:
            return []
        if not force and now_ms - self._pending_blink_ms <= self.settings.double_gap_ms:
            return []
        self._pending_blink_ms = None
        return [GestureAction.CLICK]

    def _update_mouth(
        self, signal: FrameSignals, now: float, actions: List[GestureAction]
    ) -> None:
        self._mouth_streak = self._mouth_streak + 1 if signal.mouth_open else 0

        if self._mouth_active and not signal.mouth_open:
            self._mouth_active = False

        ready = self._mouth_streak >= self.settings.mouth_hold_frames
        cooled = (
            self._last_mouth_ms is None
            or now - self._last_mouth_ms >= self.settings.mouth_cooldown_ms
        )
        if ready and not self._mouth_active and cooled:
            self._mouth_active = True
            self._last_mouth_ms = now
            actions.append(GestureAction.DICTATION_TOGGLE)

    def _update_blink(
        self, signal: FrameSignals, now: float, actions: List[GestureAction]
    ) -> None:
        eligible = signal.face_found and signal.eyes_usable
        closed = eligible and signal.both_closed
        self._closed_streak = self._closed_streak + 1 if closed else 0

        confirmed = self._closed_streak == self.settings.eye_hold_frames
        spaced = (
            self._last_blink_ms is None
            or now - self._last_blink_ms >= self.settings.blink_min_gap_ms
        )
        if confirmed and spaced:
            self._last_blink_ms = now
            if (
                self._pending_blink_ms is not None
                and now - self._pending_blink_ms <= self.settings.double_gap_ms
            ):
                self._pending_blink_ms = None
                actions.append(GestureAction.DOUBLE_CLICK)
            else:
                self._pending_blink_ms = now

        if (
            self._pending_blink_ms is not None
            and now - self._pending_blink_ms > self.settings.double_gap_ms
        ):
            self._pending_blink_ms = None
            actions.append(GestureAction.CLICK)
