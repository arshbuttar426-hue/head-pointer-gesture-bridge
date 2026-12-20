from __future__ import annotations

from dataclasses import dataclass

from .parallax_math import clamp


@dataclass
class LevelState:
    center: float
    y: float
    z: float
    base: float
    offset: float = 0.0
    slope: float = 0.0
    ref_z: float = 0.0
    anchor_y: float = 0.0
    anchor_z: float = 0.0
    marked_ms: float = 0.0
    moving: bool = False


class LevelStabilizer:
    """Port of index.html levelY / depthBias / resetLevel.

    Fore/aft chair motion should change perspective without dragging the
    horizon. A tilted camera leaks depth into vertical image position; this
    learns that slope only during mostly-depth motion.
    """

    def __init__(
        self,
        scale: float = 1.0,
        height_mode: str = "auto",
        dims_oy: float = 0.0,
    ):
        self.scale = scale
        self.height_mode = height_mode
        self.dims_oy = dims_oy
        self.state: LevelState | None = None

    def reset(self) -> None:
        self.state = None

    def depth_bias(self, z: float) -> float:
        state = self.state
        if state is None:
            return 0.0
        return state.offset + state.slope * (z - state.ref_z)

    def level_y(
        self,
        y: float,
        z: float,
        time_ms: float,
        locked: bool,
        restarting: bool = False,
    ) -> float:
        if self.height_mode == "free":
            return y
        scale = self.scale
        if self.state is None or not locked:
            self.state = LevelState(
                center=y,
                y=y,
                z=z,
                base=y,
                ref_z=z,
                anchor_y=y,
                anchor_z=z,
                marked_ms=time_ms,
            )
        state = self.state
        if self.height_mode == "fixed":
            return state.center

        dz = z - state.z
        dy = y - state.y
        distance = abs(dz)
        depth_run = (
            distance > 0.011 * scale
            and abs(dy) < 0.81 * distance + 0.008 * scale
        )
        if not state.moving and depth_run:
            state.moving = True
            state.anchor_z = z
            state.anchor_y = y
            state.marked_ms = time_ms

        if state.moving:
            local_y = y - state.anchor_y
            local_z = z - state.anchor_z
            vertical = abs(local_y) > 0.010 * scale + abs(local_z) * 0.86
            if abs(local_z) > 0.009 * scale and not vertical:
                state.anchor_z = z
                state.anchor_y = y
                state.marked_ms = time_ms
            if distance > 0.065 * scale and not vertical and not restarting:
                state.slope += 0.12 * (clamp(dy / dz, -0.72, 0.72) - state.slope)
            if vertical or time_ms - state.marked_ms > 165:
                state.z = state.anchor_z if vertical else z
                state.y = state.anchor_y if vertical else y
                state.moving = False
                dz = z - state.z
                dy = y - state.y

        result = state.base
        if not state.moving:
            lift = dy - state.slope * dz
            result += lift
            if abs(lift) > 0.009 * scale:
                state.base = result
                state.z = z
                state.y = y
        state.ref_z = z
        state.offset = y - result
        return result

    @property
    def bias_y(self) -> float:
        if self.state is None:
            return 0.0
        return self.state.center - self.dims_oy
