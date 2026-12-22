from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Optional, Tuple

from .config import Settings
from .detection_priors import nose_jump_limit
from .events import FrameSignals
from .parallax_math import OneEuro, clamp


@dataclass
class PointerRange:
    """Nose positions at the edges of the comfortable head range.

    Values are Vision normalized image coordinates, so they are independent of
    camera resolution. `head_left_x` is the nose x when the head is at the
    user's left edge; the centre is the neutral nose position. The map is a
    broken line through (left edge -> 0), (centre -> 0.5), (right edge -> 1).
    """

    head_left_x: float = 0.62
    head_right_x: float = 0.38
    head_up_y: float = 0.62
    head_down_y: float = 0.38
    center_x: float = 0.5
    center_y: float = 0.5

    def unit_position(self, nose_x: float, nose_y: float) -> Tuple[float, float]:
        """Map a nose point to 0..1, where (0,0) is head low-left."""
        u = self._axis(nose_x, self.center_x, self.head_left_x, self.head_right_x)
        v = self._axis(nose_y, self.center_y, self.head_down_y, self.head_up_y)
        return u, v

    @staticmethod
    def _axis(value: float, center: float, left_edge: float, right_edge: float) -> float:
        if not all(
            math.isfinite(number) for number in (value, center, left_edge, right_edge)
        ):
            return 0.5
        delta = value - center
        if abs(delta) < 1e-9:
            return 0.5
        to_left = left_edge - center
        to_right = right_edge - center
        # A broken calibration can put both edges on one side of the centre.
        # Mirror the missing edge, so the map stays monotonic.
        if to_left * to_right > 0.0:
            if abs(to_left) >= abs(to_right):
                to_right = -to_left
            else:
                to_left = -to_right
        if abs(to_left) > 1e-9 and (delta > 0) == (to_left > 0):
            return clamp(0.5 - 0.5 * delta / to_left, 0.0, 1.0)
        if abs(to_right) > 1e-9:
            return clamp(0.5 + 0.5 * delta / to_right, 0.0, 1.0)
        return 0.5

    def shift_to(self, center_x: float, center_y: float) -> None:
        """Move the whole range, so the learned travel width is kept."""
        delta_x = center_x - self.center_x
        delta_y = center_y - self.center_y
        self.head_left_x += delta_x
        self.head_right_x += delta_x
        self.head_up_y += delta_y
        self.head_down_y += delta_y
        self.center_x = center_x
        self.center_y = center_y

    def spans(self) -> Tuple[float, float]:
        return (
            abs(self.center_x - self.head_left_x) + abs(self.head_right_x - self.center_x),
            abs(self.head_up_y - self.center_y) + abs(self.center_y - self.head_down_y),
        )


class HeadMouse:
    """Turns the tracked nose tip into a screen position.

    The nose is the anchor point because it moves with the whole head and is
    not affected by eye blinks. A calibrated range maps the full comfortable
    head travel onto the full screen.
    """

    def __init__(self, settings: Settings, predict: bool = True):
        self.settings = settings
        self.predict = predict
        self.range = PointerRange(
            head_left_x=settings.head_left_x,
            head_right_x=settings.head_right_x,
            head_up_y=settings.head_up_y,
            head_down_y=settings.head_down_y,
            center_x=settings.nose_center_x,
            center_y=settings.nose_center_y,
        )
        d_cutoff = settings.cursor_one_euro_d_cutoff
        self.fx = OneEuro(
            settings.cursor_one_euro_min_cutoff,
            settings.cursor_one_euro_beta,
            d_cutoff,
        )
        self.fy = OneEuro(
            settings.cursor_one_euro_min_cutoff,
            settings.cursor_one_euro_beta,
            d_cutoff,
        )
        self.last_nose: Optional[Tuple[float, float]] = None
        self.last_ndc: Optional[Tuple[float, float]] = None
        self._auto_start: Optional[float] = None
        self._auto_done = False
        self._auto_x: list[float] = []
        self._auto_y: list[float] = []
        self.lead_ms = settings.cursor_predict_ms
        self.vel_x = 0.0
        self.vel_y = 0.0
        self.advance_ndc: Optional[Tuple[float, float]] = None
        self._last_t: Optional[float] = None
        self._prev_x = 0.0
        self._prev_y = 0.0
        self._last_good_t: Optional[float] = None
        self._held_nose: Optional[Tuple[float, float]] = None
        self._last_emitted_ndc: Optional[Tuple[float, float]] = None
        self._deadzone_anchor: Optional[Tuple[float, float]] = None

    def reset(self) -> None:
        self.fx.reset()
        self.fy.reset()
        self.last_nose = None
        self.last_ndc = None
        self._auto_start = None
        self._auto_done = False
        self._auto_x = []
        self._auto_y = []
        self.vel_x = 0.0
        self.vel_y = 0.0
        self.advance_ndc = None
        self._last_t = None
        self._last_good_t = None
        self._held_nose = None
        self._last_emitted_ndc = None
        self._deadzone_anchor = None

    def recenter(self) -> None:
        """Take the current nose as neutral and keep the learned travel."""
        if self.last_nose is None:
            return
        self.range.shift_to(self.last_nose[0], self.last_nose[1])
        # Range changed underfoot; let next frame re-anchor smoothly.
        self._last_emitted_ndc = None
        self._deadzone_anchor = None

    def _auto_center_step(self, t: float, nose_x: float, nose_y: float) -> None:
        if not self.settings.auto_center or self._auto_done:
            return
        if self._auto_start is None:
            self._auto_start = t
        self._auto_x.append(nose_x)
        self._auto_y.append(nose_y)
        if (t - self._auto_start) * 1000.0 < self.settings.auto_center_ms:
            return
        self.range.shift_to(
            statistics.median(self._auto_x), statistics.median(self._auto_y)
        )
        self._auto_x = []
        self._auto_y = []
        self._auto_start = None
        self._auto_done = True
        # Range shifted; re-anchor so deadzone doesn't hold a stale point.
        self._last_emitted_ndc = None
        self._deadzone_anchor = None

    def _to_ndc(self, nose_x: float, nose_y: float) -> Tuple[float, float]:
        u, v = self.range.unit_position(nose_x, nose_y)
        ndc_x = (u * 2.0 - 1.0) * self.settings.cursor_gain_x
        ndc_y = (v * 2.0 - 1.0) * self.settings.cursor_gain_y
        if self.settings.cursor_invert_x:
            ndc_x = -ndc_x
        if self.settings.cursor_invert_y:
            ndc_y = -ndc_y
        return ndc_x, ndc_y

    def _track_velocity(self, t: float, nose_x: float, nose_y: float) -> None:
        """Smoothed nose velocity in nose units per second."""
        dt = 0.0 if self._last_t is None else t - self._last_t
        if 0.0 < dt <= 0.25:
            alpha = 0.25
            self.vel_x += alpha * ((nose_x - self._prev_x) / dt - self.vel_x)
            self.vel_y += alpha * ((nose_y - self._prev_y) / dt - self.vel_y)
        elif dt > 0.25:
            self.vel_x = 0.0
            self.vel_y = 0.0
        self._prev_x = nose_x
        self._prev_y = nose_y
        self._last_t = t

    def update(self, signal: FrameSignals) -> Optional[Tuple[float, float]]:
        """Return NDC (-1..1, y up) or None when the nose is not visible.

        The point is moved ahead along the direction of travel by the smoothed
        velocity times the lead time. The lead is capped in screen space, so a
        fast head jerk cannot fling the pointer across the screen.
        """
        if not math.isfinite(signal.timestamp_ms):
            return None
        t = signal.timestamp_ms / 1000.0

        nose = None
        if signal.face_found and signal.nose_visible:
            if math.isfinite(signal.nose_x) and math.isfinite(signal.nose_y):
                nose = (signal.nose_x, signal.nose_y)

        if nose is None:
            # Brief dropout (blink/angle/light): hold last good nose briefly.
            if (
                self._held_nose is not None
                and self._last_good_t is not None
                and (t - self._last_good_t) * 1000.0 <= self.settings.nose_hold_ms
            ):
                nose = self._held_nose
            else:
                return None
        else:
            # Reject impossible jumps from landmark glitches.
            if self._held_nose is not None and self._last_good_t is not None:
                dt = t - self._last_good_t
                if 0 < dt <= 0.25:
                    jump = math.hypot(nose[0] - self._held_nose[0], nose[1] - self._held_nose[1])
                    limit = nose_jump_limit(signal.face_width_norm, self.settings.max_nose_jump)
                    if jump > limit:
                        if (t - self._last_good_t) * 1000.0 <= self.settings.nose_hold_ms:
                            nose = self._held_nose
                        else:
                            return None
            self._held_nose = nose
            self._last_good_t = t

        nose_x = self.fx.filter(nose[0], t)
        nose_y = self.fy.filter(nose[1], t)
        self.last_nose = (nose_x, nose_y)
        self._auto_center_step(t, nose_x, nose_y)
        self._track_velocity(t, nose_x, nose_y)

        raw = self._to_ndc(nose_x, nose_y)
        offset_x = 0.0
        offset_y = 0.0
        if self.predict and self.lead_ms > 0.0:
            lead_s = self.lead_ms / 1000.0
            guess = self._to_ndc(
                nose_x + self.vel_x * lead_s, nose_y + self.vel_y * lead_s
            )
            limit = max(0.0, self.settings.cursor_predict_max_ndc)
            offset_x = clamp(guess[0] - raw[0], -limit, limit)
            offset_y = clamp(guess[1] - raw[1], -limit, limit)
        self.advance_ndc = (offset_x, offset_y)

        ndc = (
            clamp(raw[0] + offset_x, -1.0, 1.0),
            clamp(raw[1] + offset_y, -1.0, 1.0),
        )

        # Swivel/stability: ignore micro-jitter (natural head sway) but keep
        # intentional movement continuous. While inside the deadzone around the
        # last intentional point, hold the cursor. When the nose moves out of the
        # deadzone, emit the position minus the deadzone radius in the direction
        # of travel so motion resumes smoothly (no jump).
        dz = max(0.0, float(getattr(self.settings, "cursor_deadzone_ndc", 0.0)))
        if dz > 0.0:
            if self._deadzone_anchor is None:
                self._deadzone_anchor = ndc
            dx = ndc[0] - self._deadzone_anchor[0]
            dy = ndc[1] - self._deadzone_anchor[1]
            dist = math.hypot(dx, dy)
            if dist <= dz:
                held = self._last_emitted_ndc if self._last_emitted_ndc is not None else self._deadzone_anchor
                self.advance_ndc = (0.0, 0.0)
                self.last_ndc = held
                self._last_emitted_ndc = held
                return self.last_ndc
            scale = (dist - dz) / dist
            ndc = (
                clamp(self._deadzone_anchor[0] + dx * scale, -1.0, 1.0),
                clamp(self._deadzone_anchor[1] + dy * scale, -1.0, 1.0),
            )
            self._deadzone_anchor = ndc

        self._last_emitted_ndc = ndc
        self.last_ndc = ndc
        return self.last_ndc
