from __future__ import annotations

from dataclasses import dataclass

from .parallax_math import EyePoint, clamp


@dataclass(frozen=True)
class Frustum:
    left: float
    right: float
    left_top: float  # named top in Three.js makePerspective
    bottom: float
    near: float
    far: float

    def as_matrix_args(self) -> tuple[float, float, float, float, float, float]:
        return self.left, self.right, self.left_top, self.bottom, self.near, self.far


def off_axis_frustum_bounds(
    eye: EyePoint,
    left: float,
    right: float,
    bottom: float,
    top: float,
    near: float = 0.005,
    far: float = 10.0,
) -> Frustum:
    """Port of setOffAxis(cam, ex, ey, ez, l, r, b, t)."""
    ez = max(0.05, eye.z)
    k = near / ez
    return Frustum(
        left=(left - eye.x) * k,
        right=(right - eye.x) * k,
        left_top=(top - eye.y) * k,
        bottom=(bottom - eye.y) * k,
        near=near,
        far=far,
    )


def off_axis_frustum(
    eye: EyePoint,
    screen_half_width_m: float,
    screen_half_height_m: float,
    near: float = 0.005,
    far: float = 10.0,
) -> Frustum:
    """Port of updateOffAxisProjection / setOffAxis.

    Screen is the rectangle at z=0; eye at (ex, ey, ez). The frustum side planes
    pass through the eye and the screen edges.
    """
    half_width = screen_half_width_m
    half_height = screen_half_height_m
    return off_axis_frustum_bounds(
        eye, -half_width, half_width, -half_height, half_height, near, far
    )


def mirror_frustum(
    eye: EyePoint,
    screen_half_width_m: float,
    screen_half_height_m: float,
    near: float = 0.005,
    far: float = 10.0,
) -> Frustum:
    """Floor-reflection pass from renderOnce() in index.html."""
    eye_y = -2.0 * screen_half_height_m - eye.y
    return off_axis_frustum_bounds(
        EyePoint(eye.x, eye_y, eye.z),
        -screen_half_width_m,
        screen_half_width_m,
        -3.0 * screen_half_height_m,
        -screen_half_height_m,
        near,
        far,
    )


def stereo_eye_points(eye: EyePoint, ipd_m: float) -> tuple[EyePoint, EyePoint]:
    """Left/right eye points for crystals.html-style red/cyan stereo."""
    half = ipd_m / 2.0
    return (
        EyePoint(eye.x - half, eye.y, eye.z),
        EyePoint(eye.x + half, eye.y, eye.z),
    )


def screen_px_to_ndc(
    x_px: float, y_px: float, width_px: int, height_px: int
) -> tuple[float, float]:
    """Quartz pointer coordinates are top-left origin."""
    ndc_x = (x_px / max(width_px, 1)) * 2.0 - 1.0
    ndc_y = 1.0 - (y_px / max(height_px, 1)) * 2.0
    return ndc_x, ndc_y


def world_to_screen_ndc(
    eye: EyePoint,
    point: tuple[float, float, float],
    screen_half_width_m: float,
    screen_half_height_m: float,
) -> tuple[float, float]:
    """Project a world point onto the z=0 screen window as NDC."""
    ex, ey, ez = eye.as_tuple()
    px, py, pz = point
    denom = ez - pz
    if denom <= 1e-6:
        return 0.0, 0.0
    t = ez / denom
    screen_x = ex + t * (px - ex)
    screen_y = ey + t * (py - ey)
    return screen_x / screen_half_width_m, screen_y / screen_half_height_m


def screen_ndc_to_world(
    eye: EyePoint,
    ndc_x: float,
    ndc_y: float,
    world_z_m: float,
    screen_half_width_m: float,
    screen_half_height_m: float,
) -> tuple[float, float, float]:
    """Back-project a screen point to a chosen depth plane."""
    ex, ey, ez = eye.as_tuple()
    screen_x = ndc_x * screen_half_width_m
    screen_y = ndc_y * screen_half_height_m
    ez_safe = max(ez, 0.05)
    t = (ez_safe - world_z_m) / ez_safe
    return (
        ex + t * (screen_x - ex),
        ey + t * (screen_y - ey),
        world_z_m,
    )


def clamp_ndc(ndc_x: float, ndc_y: float) -> tuple[float, float]:
    return clamp(ndc_x, -1.0, 1.0), clamp(ndc_y, -1.0, 1.0)
