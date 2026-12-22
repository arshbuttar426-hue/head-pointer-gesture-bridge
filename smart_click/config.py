from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

_TRUE = {"true", "1", "yes", "on"}
_FALSE = {"false", "0", "no", "off"}


def _coerce(value: Any, default: Any) -> tuple[Any, bool]:
    """Return (usable value, True) or (default, False) when the type is wrong."""
    if isinstance(default, bool):
        if isinstance(value, bool):
            return value, True
        if isinstance(value, str):
            text = value.strip().lower()
            if text in _TRUE:
                return True, True
            if text in _FALSE:
                return False, True
        return default, False
    if isinstance(default, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return default, False
        number = float(value)
        if not math.isfinite(number):
            return default, False
        return number, True
    if isinstance(default, int):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return default, False
        if isinstance(value, float) and not math.isfinite(value):
            return default, False
        return int(value), True
    if isinstance(default, str):
        if isinstance(value, str):
            return value, True
        return default, False
    return value, True


@dataclass
class Settings:
    eye_closed_max: float = 0.14
    # Lip height over lip width, from live data (closed near 0.3, open well
    # above 0.5). Run `--mode calibrate` to tune it for one face.
    mouth_open_min: float = 0.55
    min_eye_width_px: float = 22.0
    max_yaw_deg: float = 30.0
    min_face_quality: float = 0.15
    eye_hold_frames: int = 2
    mouth_hold_frames: int = 3
    double_gap_ms: int = 420
    blink_min_gap_ms: int = 100
    mouth_cooldown_ms: int = 700
    camera_index: int = 0
    target_fps: int = 30

    # Detection robustness.
    low_light_luma: float = 55.0
    enhance_clip_limit: float = 2.0
    enhance_tile_grid: int = 8
    nose_hold_ms: float = 180.0
    max_nose_jump: float = 0.18
    max_pointing_yaw_deg: float = 55.0

    # Ported from Lukeelston/parallax
    screen_width_mm: float = 600.0
    screen_height_mm: float = 340.0
    camera_offset_mm: float = 200.0
    tracking_scale: float = 1.0
    near_m: float = 0.005
    far_m: float = 10.0
    ipd_mm: float = 63.0
    eye_tau: float = 0.014
    predict_ms: float = 20.0
    height_mode: str = "auto"  # "auto", "fixed", or "free"
    one_euro_min_cutoff: float = 1.3
    one_euro_beta: float = 45.0
    one_euro_min_cutoff_z: float = 0.6
    one_euro_beta_z: float = 16.0
    one_euro_d_cutoff: float = 1.5
    face_ref_width_norm: float = 0.25
    default_distance_m: float = 0.6

    # Cursor driving (when native Head Pointer is not moving the pointer).
    cursor_gain_x: float = 1.0
    cursor_gain_y: float = 1.0
    cursor_invert_x: bool = False
    cursor_invert_y: bool = False
    use_nose_anchor: bool = True
    # Smoother = lower min_cutoff/beta (more "swivel" drift, a bit more lag).
    cursor_one_euro_min_cutoff: float = 0.45
    cursor_one_euro_beta: float = 8.0
    cursor_one_euro_d_cutoff: float = 1.5

    # Forward guess: the pointer is placed a little ahead of the smoothed
    # nose point, along its direction of travel. Off by default: it felt worse
    # than the plain smoothed point. Use --predict-ms 30 to try it.
    cursor_predict_ms: float = 0.0
    cursor_predict_max_ndc: float = 0.04
    # Ignore micro-jitter: nose must move this NDC distance before cursor moves.
    # Soft/continuous deadzone so movement starts smoothly (no jump).
    cursor_deadzone_ndc: float = 0.012

    # Nose positions (Vision normalized image coords) at the edges of the
    # comfortable head range. Set by `--mode calibrate-cursor`.
    head_left_x: float = 0.62
    head_right_x: float = 0.38
    head_up_y: float = 0.62
    head_down_y: float = 0.38
    # Neutral nose position. The range shifts with it, so a posture change
    # does not push the pointer to an edge.
    nose_center_x: float = 0.5
    nose_center_y: float = 0.5
    auto_center: bool = True
    auto_center_ms: float = 1200.0

    # Head direction state from the face outline ends (the ear sides).
    # A side counts as turned away when its nose distance, as a share of the
    # face width, is this much smaller than the other side.
    ear_asymmetry: float = 0.2
    # Neutral side asymmetry, learned by `--mode calibrate-cursor`.
    ear_bias: float = 0.0
    # Circular (nod or roll) motion speed, in face widths per second.
    ear_vertical_speed: float = 0.9
    # A turn or circular state must repeat this many frames before it counts,
    # so one noisy frame cannot flip the state.
    head_state_hold_frames: int = 2

    def __post_init__(self) -> None:
        """Keep every value in a range the rest of the code can rely on."""
        self.eye_closed_max = _clamp(self.eye_closed_max, 0.01, 1.0)
        self.mouth_open_min = _clamp(self.mouth_open_min, 0.0, 1.0)
        self.min_eye_width_px = max(1.0, self.min_eye_width_px)
        self.max_yaw_deg = _clamp(self.max_yaw_deg, 1.0, 90.0)
        self.min_face_quality = _clamp(self.min_face_quality, 0.0, 1.0)
        self.eye_hold_frames = max(1, self.eye_hold_frames)
        self.mouth_hold_frames = max(1, self.mouth_hold_frames)
        self.double_gap_ms = max(0, self.double_gap_ms)
        self.blink_min_gap_ms = max(0, self.blink_min_gap_ms)
        self.mouth_cooldown_ms = max(0, self.mouth_cooldown_ms)
        self.camera_index = max(0, self.camera_index)
        self.target_fps = _clamp(self.target_fps, 1, 240)

        self.low_light_luma = _clamp(self.low_light_luma, 0.0, 255.0)
        self.enhance_clip_limit = _clamp(self.enhance_clip_limit, 0.1, 10.0)
        self.enhance_tile_grid = _clamp(self.enhance_tile_grid, 1, 32)
        self.nose_hold_ms = _clamp(self.nose_hold_ms, 0.0, 2000.0)
        self.max_nose_jump = _clamp(self.max_nose_jump, 0.01, 1.0)
        self.max_pointing_yaw_deg = _clamp(self.max_pointing_yaw_deg, 1.0, 90.0)

        self.screen_width_mm = max(1.0, self.screen_width_mm)
        self.screen_height_mm = max(1.0, self.screen_height_mm)
        self.tracking_scale = max(1e-3, self.tracking_scale)
        self.far_m = max(self.near_m + 1e-3, self.far_m)
        self.ipd_mm = max(1.0, self.ipd_mm)
        self.eye_tau = max(0.0, self.eye_tau)
        self.predict_ms = max(0.0, self.predict_ms)
        if self.height_mode not in ("auto", "fixed", "free"):
            self.height_mode = "auto"
        self.one_euro_min_cutoff = max(1e-3, self.one_euro_min_cutoff)
        self.one_euro_min_cutoff_z = max(1e-3, self.one_euro_min_cutoff_z)
        self.one_euro_beta = max(0.0, self.one_euro_beta)
        self.one_euro_beta_z = max(0.0, self.one_euro_beta_z)
        self.one_euro_d_cutoff = max(1e-3, self.one_euro_d_cutoff)
        self.face_ref_width_norm = max(1e-3, self.face_ref_width_norm)
        self.default_distance_m = max(1e-3, self.default_distance_m)

        self.cursor_gain_x = _clamp(self.cursor_gain_x, -5.0, 5.0)
        self.cursor_gain_y = _clamp(self.cursor_gain_y, -5.0, 5.0)
        self.cursor_one_euro_min_cutoff = max(1e-3, self.cursor_one_euro_min_cutoff)
        self.cursor_one_euro_beta = max(0.0, self.cursor_one_euro_beta)
        self.cursor_one_euro_d_cutoff = max(1e-3, self.cursor_one_euro_d_cutoff)
        self.cursor_predict_ms = _clamp(self.cursor_predict_ms, 0.0, 500.0)
        self.cursor_predict_max_ndc = _clamp(self.cursor_predict_max_ndc, 0.0, 1.0)
        self.cursor_deadzone_ndc = _clamp(getattr(self, "cursor_deadzone_ndc", 0.012), 0.0, 0.5)

        self.head_left_x = _clamp(self.head_left_x, 0.0, 1.0)
        self.head_right_x = _clamp(self.head_right_x, 0.0, 1.0)
        self.head_up_y = _clamp(self.head_up_y, 0.0, 1.0)
        self.head_down_y = _clamp(self.head_down_y, 0.0, 1.0)
        self.nose_center_x = _clamp(self.nose_center_x, 0.0, 1.0)
        self.nose_center_y = _clamp(self.nose_center_y, 0.0, 1.0)
        self.auto_center_ms = _clamp(self.auto_center_ms, 0.0, 10000.0)

        self.ear_asymmetry = _clamp(self.ear_asymmetry, 1e-3, 2.0)
        self.ear_bias = _clamp(self.ear_bias, -2.0, 2.0)
        self.ear_vertical_speed = _clamp(self.ear_vertical_speed, 1e-3, 100.0)
        self.head_state_hold_frames = _clamp(self.head_state_hold_frames, 1, 30)

    @classmethod
    def load(cls, path: Path) -> "Settings":
        """Read the file, or return defaults when it is missing or broken."""
        if not path.exists():
            return cls()
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            print(f"[settings] cannot read {path}: {error}. Using defaults.", flush=True)
            return cls()
        if not isinstance(data, dict):
            print(f"[settings] {path} is not a JSON object. Using defaults.", flush=True)
            return cls()

        defaults = {field.name: field.default for field in fields(cls)}
        values = {}
        for key, value in data.items():
            if key not in defaults:
                continue
            coerced, ok = _coerce(value, defaults[key])
            if not ok:
                print(f"[settings] ignored bad value for {key}: {value!r}", flush=True)
            values[key] = coerced
        return cls(**values)

    def save(self, path: Path) -> None:
        """Write the file in one step, so a crash cannot leave half a file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(asdict(self), indent=2) + "\n"
        temp = path.with_name(path.name + ".tmp")
        temp.write_text(text)
        os.replace(temp, path)


def _clamp(value: float, low: float, high: float) -> float:
    if not math.isfinite(value):
        return low
    return max(low, min(high, value))
