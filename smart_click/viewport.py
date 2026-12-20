from __future__ import annotations

from dataclasses import dataclass

from .parallax_math import EyePoint
from .projection import Frustum, mirror_frustum, off_axis_frustum


@dataclass(frozen=True)
class Viewport:
    """Physical screen window in metres, relative to monitor centre."""

    half_width_m: float
    half_height_m: float
    offset_x_m: float = 0.0
    offset_y_m: float = 0.0
    near_m: float = 0.005
    far_m: float = 10.0

    def frustum(self, eye: EyePoint) -> Frustum:
        local_eye = EyePoint(
            eye.x - self.offset_x_m,
            eye.y - self.offset_y_m,
            eye.z,
        )
        return off_axis_frustum(
            local_eye,
            self.half_width_m,
            self.half_height_m,
            self.near_m,
            self.far_m,
        )

    def mirror(self, eye: EyePoint) -> Frustum:
        local_eye = EyePoint(
            eye.x - self.offset_x_m,
            eye.y - self.offset_y_m,
            eye.z,
        )
        return mirror_frustum(
            local_eye,
            self.half_width_m,
            self.half_height_m,
            self.near_m,
            self.far_m,
        )


def compute_viewport(
    screen_width_mm: float,
    window_width_px: int,
    window_height_px: int,
    display_width_px: int,
    display_height_px: int,
    window_x_px: int = 0,
    window_y_px: int = 0,
    outer_width_px: int | None = None,
    outer_height_px: int | None = None,
    near_m: float = 0.005,
    far_m: float = 10.0,
) -> Viewport:
    """Port of index.html computeViewport().

    All inputs are pixel geometry; output is a physical window in metres.
    """
    outer_width = outer_width_px or window_width_px
    outer_height = outer_height_px or window_height_px
    mm_per_px = max(100.0, screen_width_mm) / max(1, display_width_px)
    half_width = max(0.02, window_width_px * mm_per_px / 2000.0)
    half_height = max(0.02, window_height_px * mm_per_px / 2000.0)

    cx = (
        window_x_px
        + (outer_width - window_width_px) / 2.0
        + window_width_px / 2.0
        - display_width_px / 2.0
    )
    cy = (
        window_y_px
        + (outer_height - window_height_px)
        + window_height_px / 2.0
        - display_height_px / 2.0
    )
    plausible = abs(cx) < display_width_px and abs(cy) < display_height_px
    return Viewport(
        half_width_m=half_width,
        half_height_m=half_height,
        offset_x_m=cx * mm_per_px / 1000.0 if plausible else 0.0,
        offset_y_m=-cy * mm_per_px / 1000.0 if plausible else 0.0,
        near_m=near_m,
        far_m=far_m,
    )


def mac_fullscreen_viewport(
    screen_width_mm: float,
    display_size_px: tuple[int, int],
    near_m: float = 0.005,
    far_m: float = 10.0,
) -> Viewport:
    width, height = display_size_px
    return compute_viewport(
        screen_width_mm,
        width,
        height,
        width,
        height,
        near_m=near_m,
        far_m=far_m,
    )
