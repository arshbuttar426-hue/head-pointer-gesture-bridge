from __future__ import annotations

from .config import Settings
from .events import FrameSignals
from .parallax_math import clamp
from .pose_source import EyeSample

EPS = 1e-6


def eye_sample_from_signal(signal: FrameSignals, settings: Settings) -> EyeSample | None:
    """Approximate parallax's eye point from Apple Vision face geometry.

    This is a fallback adapter. MediaPipe's facialTransformationMatrixes give a
    better translation estimate; Apple Vision gives a bounding box instead.
    """
    if not signal.face_found:
        return None

    scale = settings.tracking_scale
    screen_w = settings.screen_width_mm / 1000.0
    screen_h = settings.screen_height_mm / 1000.0

    # Raw front-facing camera x is mirrored relative to user-right.
    # The nose tip is a steadier anchor than the face box centre.
    if settings.use_nose_anchor and signal.nose_visible:
        anchor_x, anchor_y = signal.nose_x, signal.nose_y
    else:
        anchor_x, anchor_y = signal.face_center_x, signal.face_center_y

    x = (0.5 - anchor_x) * screen_w * 2.0 * scale
    y = (
        (anchor_y - 0.5) * screen_h * 2.0 * scale
        - settings.camera_offset_mm / 1000.0
    )
    z = clamp(
        settings.default_distance_m
        * settings.face_ref_width_norm
        / max(signal.face_width_norm, EPS),
        0.18,
        1.5,
    )
    return EyeSample(x, y, z, signal.timestamp_ms / 1000.0, signal.face_confidence)
