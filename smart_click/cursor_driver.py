from __future__ import annotations

import math
from typing import Tuple

import Quartz

from .config import Settings
from .parallax_math import EyePoint, clamp


def display_size_px() -> Tuple[int, int]:
    """Screen size in pointer units (points), which is what mouse events use.

    On a Retina or scaled display the pixel count is larger than the pointer
    area, so the display bounds are the correct source. Pixels are only a
    fallback for a display that reports no bounds.
    """
    display = Quartz.CGMainDisplayID()
    bounds = Quartz.CGDisplayBounds(display)
    width = float(bounds.size.width)
    height = float(bounds.size.height)
    if width >= 1.0 and height >= 1.0:
        return (int(round(width)), int(round(height)))
    return (
        int(Quartz.CGDisplayPixelsWide(display)),
        int(Quartz.CGDisplayPixelsHigh(display)),
    )


def eye_to_screen(
    eye: EyePoint,
    settings: Settings,
    size_px: Tuple[int, int],
) -> Tuple[float, float]:
    """Map the tracked eye point to display pixels using physical screen size."""
    width, height = size_px
    half_width_m = settings.screen_width_mm / 2000.0
    half_height_m = settings.screen_height_mm / 2000.0

    nx = clamp(eye.x / half_width_m, -1.0, 1.0) * settings.cursor_gain_x
    ny = clamp(eye.y / half_height_m, -1.0, 1.0) * settings.cursor_gain_y
    if settings.cursor_invert_x:
        nx = -nx
    if settings.cursor_invert_y:
        ny = -ny

    x = (clamp(nx, -1.0, 1.0) + 1.0) / 2.0 * width
    y = (1.0 - clamp(ny, -1.0, 1.0)) / 2.0 * height
    return (x, y)


class CursorDriver:
    """Posts mouse-move events from the tracked head/eye point."""

    def __init__(
        self,
        settings: Settings,
        size_px: Tuple[int, int] | None = None,
        dry_run: bool = False,
    ):
        self.settings = settings
        self.size_px = size_px or display_size_px()
        self.dry_run = dry_run
        self.last_point: Tuple[float, float] | None = None
        self.posted = 0
        self.skipped = 0

    def move(self, eye: EyePoint) -> Tuple[float, float]:
        point = eye_to_screen(eye, self.settings, self.size_px)
        self._post(point)
        return point

    def move_ndc(self, ndc_x: float, ndc_y: float) -> Tuple[float, float]:
        """Move the pointer to a calibrated screen position (NDC, y up)."""
        point = ndc_to_screen(ndc_x, ndc_y, self.size_px)
        self._post(point)
        return point

    def _post(self, point: Tuple[float, float]) -> bool:
        """Post one move event. Returns True when an event was posted."""
        x, y = point
        if not (math.isfinite(x) and math.isfinite(y)):
            self.skipped += 1
            return False
        # The pointer cannot sit between two points, so a repeat is wasted work.
        if self.last_point is not None and (
            round(x) == round(self.last_point[0])
            and round(y) == round(self.last_point[1])
        ):
            self.skipped += 1
            return False
        self.last_point = (x, y)
        if self.dry_run:
            return False
        event = Quartz.CGEventCreateMouseEvent(
            None, Quartz.kCGEventMouseMoved, (x, y), Quartz.kCGMouseButtonLeft
        )
        if event is None:
            self.skipped += 1
            return False
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
        self.posted += 1
        return True


def ndc_to_screen(
    ndc_x: float, ndc_y: float, size_px: Tuple[int, int]
) -> Tuple[float, float]:
    if not (math.isfinite(ndc_x) and math.isfinite(ndc_y)):
        return (float("nan"), float("nan"))
    width, height = size_px
    x = (clamp(ndc_x, -1.0, 1.0) + 1.0) / 2.0 * width
    y = (1.0 - clamp(ndc_y, -1.0, 1.0)) / 2.0 * height
    return (x, y)
