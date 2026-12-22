from __future__ import annotations

import math
import time
from typing import List, Tuple

import cv2
import numpy as np
import Quartz
import Vision

from .config import Settings
from .detection_priors import nose_in_face_box
from .events import FrameSignals

EPS = 1e-6


def _number(value, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _points(region) -> List[Tuple[float, float]]:
    """Points of one landmark region. Vision leaves some regions empty."""
    if region is None:
        return []
    raw = region.normalizedPoints()
    count = int(region.pointCount())
    if raw is None or count <= 0:
        return []
    return [(float(raw[index].x), float(raw[index].y)) for index in range(count)]


def _nose_tip(landmarks) -> Tuple[float, float] | None:
    """Vision nose points run from bridge to tip; the tip is the last point.

    The point is normalized to the face bounding box, not to the image.
    """
    region = landmarks.nose()
    if region is None:
        return None
    points = _points(region)
    if not points:
        return None
    return points[-1]


def _ear_ends(landmarks, bbox) -> Tuple[Tuple[float, float], Tuple[float, float]] | None:
    """The two ends of the face outline sit at the ears.

    Region points are box-normalized, so they are lifted into image coords.
    The end with the smaller image x is the user's right side.
    """
    contour = landmarks.faceContour()
    if contour is None:
        return None
    points = _points(contour)
    if len(points) < 2:
        return None
    origin_x = float(bbox.origin.x)
    origin_y = float(bbox.origin.y)
    width = float(bbox.size.width)
    height = float(bbox.size.height)
    first, last = points[0], points[-1]
    ends = [
        (origin_x + first[0] * width, origin_y + first[1] * height),
        (origin_x + last[0] * width, origin_y + last[1] * height),
    ]
    ends.sort(key=lambda point: point[0])
    return ends[0], ends[1]


def mouth_opening(lip_width: float, lip_height: float) -> float:
    """Lip height over lip width, like the eye aspect ratio.

    Both sides come from the landmark regions, which are box-normalized. The
    face box height is in image units and must not be used here.
    """
    if lip_width <= EPS:
        # No lip region: not an open mouth.
        return 0.0
    return lip_height / lip_width


def _span(region) -> Tuple[float, float]:
    points = _points(region)
    if not points:
        return 0.0, 0.0
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return max(xs) - min(xs), max(ys) - min(ys)


def _empty(timestamp_ms: float, *, frame_luma: float = 0.0, enhanced: bool = False) -> FrameSignals:
    return FrameSignals(
        timestamp_ms=timestamp_ms,
        left_open=True,
        right_open=True,
        left_visible=False,
        right_visible=False,
        mouth_open=False,
        face_found=False,
        frame_luma=frame_luma,
        enhanced=enhanced,
        detection_source="none",
    )


def frame_luma(frame) -> float:
    if frame is None or getattr(frame, "size", 0) == 0:
        return 0.0
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))


def enhance_for_detection(frame, clip_limit: float = 2.0, tile_grid: int = 8):
    """Boost contrast for low light; returns BGR image."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    size = max(1, int(tile_grid))
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(size, size))
    luma, a_channel, b_channel = cv2.split(lab)
    lab = cv2.merge((clahe.apply(luma), a_channel, b_channel))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _bbox_area(observation) -> float:
    bbox = observation.boundingBox()
    return max(0.0, float(bbox.size.width)) * max(0.0, float(bbox.size.height))


class VisionFrameSource:
    """Webcam frames -> gesture signals using Apple Vision landmarks.

    This does not use FaceID/TrueDepth data. macOS does not expose that depth
    stream to apps; yaw from Vision is used to suppress occluded-eye clicks.
    """

    # After this many failed grabs in a row the camera is opened again, so a
    # sleeping or unplugged camera does not leave the app blind for good.
    REOPEN_AFTER_FAILURES = 10

    def __init__(self, settings: Settings, camera_index: int | None = None):
        self.settings = settings
        self.index = settings.camera_index if camera_index is None else camera_index
        self.capture = cv2.VideoCapture(self.index)
        if not self.capture.isOpened():
            raise RuntimeError(f"camera {self.index} could not be opened")
        self.request = Vision.VNDetectFaceLandmarksRequest.alloc().init()
        self._failures = 0
        self.reopens = 0

    def release(self) -> None:
        self.capture.release()

    def __enter__(self) -> "VisionFrameSource":
        return self

    def __exit__(self, *exc_info) -> None:
        self.release()

    def _reopen(self) -> None:
        self.capture.release()
        self.capture = cv2.VideoCapture(self.index)
        self._failures = 0
        self.reopens += 1

    def _detect(self, frame, now: float, *, enhanced: bool, luma: float) -> FrameSignals | None:
        height, width = frame.shape[:2]
        rgba = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)
        provider = Quartz.CGDataProviderCreateWithData(
            None, rgba.tobytes(), width * height * 4, None
        )
        color_space = Quartz.CGColorSpaceCreateDeviceRGB()
        bitmap_info = (
            Quartz.kCGBitmapByteOrder32Little | Quartz.kCGImageAlphaPremultipliedFirst
        )
        cg_image = Quartz.CGImageCreate(
            width,
            height,
            8,
            32,
            width * 4,
            color_space,
            bitmap_info,
            provider,
            None,
            False,
            Quartz.kCGRenderingIntentDefault,
        )
        if cg_image is None:
            return None

        handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(
            cg_image, None
        )
        success, _ = handler.performRequests_error_([self.request], None)
        observations = self.request.results() if success else None
        if not observations:
            return None

        observation = max(observations, key=_bbox_area)
        landmarks = observation.landmarks()
        if landmarks is None:
            return None

        all_points = landmarks.allPoints()
        face_points = tuple(_points(all_points)) if all_points is not None else ()

        left_width, left_height = _span(landmarks.leftEye())
        right_width, right_height = _span(landmarks.rightEye())
        lip_width, lip_height = _span(landmarks.outerLips())
        bbox = observation.boundingBox()
        face_width_norm = float(bbox.size.width)
        face_height_norm = max(float(bbox.size.height), EPS)
        face_center_x = float(bbox.origin.x) + face_width_norm / 2.0
        face_center_y = float(bbox.origin.y) + face_height_norm / 2.0

        nose = _nose_tip(landmarks)
        if nose is not None:
            nose_x = float(bbox.origin.x) + nose[0] * face_width_norm
            nose_y = float(bbox.origin.y) + nose[1] * face_height_norm
        else:
            nose_x, nose_y = face_center_x, face_center_y

        ears = _ear_ends(landmarks, bbox)
        ear_right = ears[0] if ears is not None else (face_center_x, face_center_y)
        ear_left = ears[1] if ears is not None else (face_center_x, face_center_y)

        left_ratio = left_height / max(left_width, EPS)
        right_ratio = right_height / max(right_width, EPS)
        mouth_ratio = mouth_opening(lip_width, lip_height)

        yaw_deg = math.degrees(_number(observation.yaw()))
        pitch_deg = math.degrees(_number(observation.pitch()))
        roll_raw = observation.roll()
        roll_deg = math.degrees(_number(roll_raw)) if roll_raw is not None else 0.0

        quality_raw = observation.faceCaptureQuality()
        confidence_known = quality_raw is not None
        confidence = _number(quality_raw, 0.0)
        blink_score = _number(observation.blinkScore())

        yaw_abs = abs(yaw_deg)
        yaw_ok = yaw_abs <= self.settings.max_yaw_deg
        pointing_yaw_ok = yaw_abs <= self.settings.max_pointing_yaw_deg
        quality_ok = (not confidence_known) or confidence >= self.settings.min_face_quality

        left_visible = (
            yaw_ok
            and quality_ok
            and left_width * width >= self.settings.min_eye_width_px
        )
        right_visible = (
            yaw_ok
            and quality_ok
            and right_width * width >= self.settings.min_eye_width_px
        )

        left_open = left_ratio > self.settings.eye_closed_max
        right_open = right_ratio > self.settings.eye_closed_max
        if bool(observation.isBlinking()) and left_visible and right_visible:
            left_open = False
            right_open = False

        nose_ok = nose is not None and nose_in_face_box(nose[0], nose[1])
        nose_visible = nose_ok and quality_ok and pointing_yaw_ok
        ears_visible = ears is not None and quality_ok and pointing_yaw_ok

        return FrameSignals(
            timestamp_ms=now,
            left_open=left_open,
            right_open=right_open,
            left_visible=left_visible,
            right_visible=right_visible,
            mouth_open=mouth_ratio > self.settings.mouth_open_min and quality_ok,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            blink_score=blink_score,
            face_confidence=confidence,
            face_confidence_known=confidence_known,
            left_eye_ratio=left_ratio,
            right_eye_ratio=right_ratio,
            mouth_ratio=mouth_ratio,
            face_found=True,
            face_center_x=face_center_x,
            face_center_y=face_center_y,
            face_width_norm=face_width_norm,
            face_height_norm=face_height_norm,
            face_points=face_points,
            nose_x=nose_x,
            nose_y=nose_y,
            nose_visible=nose_visible,
            ear_right_x=ear_right[0],
            ear_right_y=ear_right[1],
            ear_left_x=ear_left[0],
            ear_left_y=ear_left[1],
            ears_visible=ears_visible,
            frame_luma=luma,
            enhanced=enhanced,
            detection_source="vision",
        )

    def read(self) -> FrameSignals:
        now = time.monotonic() * 1000.0
        ok, frame = self.capture.read()
        if not ok or frame is None:
            self._failures += 1
            if self._failures >= self.REOPEN_AFTER_FAILURES:
                self._reopen()
            return _empty(now)
        self._failures = 0

        luma = frame_luma(frame)
        signal = self._detect(frame, now, enhanced=False, luma=luma)
        if signal is None and luma <= self.settings.low_light_luma:
            enhanced = enhance_for_detection(
                frame,
                clip_limit=self.settings.enhance_clip_limit,
                tile_grid=self.settings.enhance_tile_grid,
            )
            signal = self._detect(enhanced, now, enhanced=True, luma=luma)

        if signal is None:
            return _empty(now, frame_luma=luma, enhanced=False)
        return signal
