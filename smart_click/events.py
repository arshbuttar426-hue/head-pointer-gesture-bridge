from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class GestureAction(Enum):
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    DICTATION_TOGGLE = "dictation_toggle"


@dataclass(frozen=True)
class FrameSignals:
    timestamp_ms: float
    left_open: bool
    right_open: bool
    left_visible: bool
    right_visible: bool
    mouth_open: bool
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    blink_score: float = 0.0
    face_confidence: float = 0.0
    face_confidence_known: bool = False
    left_eye_ratio: float = 0.0
    right_eye_ratio: float = 0.0
    mouth_ratio: float = 0.0
    face_found: bool = True
    face_center_x: float = 0.5
    face_center_y: float = 0.5
    face_width_norm: float = 0.0
    face_height_norm: float = 0.0
    face_points: tuple[tuple[float, float], ...] = ()
    nose_x: float = 0.5
    nose_y: float = 0.5
    nose_visible: bool = False
    # Ends of the face outline near the ears, in image coords. Image left is
    # the user's right side with a front camera.
    ear_right_x: float = 0.5
    ear_right_y: float = 0.5
    ear_left_x: float = 0.5
    ear_left_y: float = 0.5
    ears_visible: bool = False
    frame_luma: float = 0.0
    enhanced: bool = False
    detection_source: str = "none"

    @property
    def eyes_usable(self) -> bool:
        return self.left_visible and self.right_visible

    @property
    def both_closed(self) -> bool:
        return not self.left_open and not self.right_open
