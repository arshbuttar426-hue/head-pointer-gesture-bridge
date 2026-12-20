from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

# Camera/depth model (MediaPipe face-math camera assumption used by source).
FOCAL_K = 0.5 / math.tan(math.radians(31.5))

# Landmark index groups.
PALM = (0, 5, 9, 13, 17)
FINGERS = ((5, 8), (9, 12), (13, 16), (17, 20))  # (MCP/base, TIP)
THUMB_TIP = 4
THUMB_IP = 3
THUMB_MCP = 2
INDEX_MCP = 5
INDEX_TIP = 8
WRIST = 0
MIDDLE_MCP = 9

# Timing constants from source.
HAND_GRACE_MS = 380
HOLD_GRACE_MS = 535
POSE_CONFIRM_MS = {
    "mouse": 0,
    "neutral": 100,
    "grab_open_guard": 44,
    "fist_held": 31,
    "fist": 29,
    "default": 20,
}
GRAB_OPEN_MIN_VOTES = 3

# Assignment cost constants from source.
ASSIGNMENT_EMPTY_COST = 0.26
ASSIGNMENT_SIDE_PENALTY = 0.029
ASSIGNMENT_DEPTH_SCALE = 0.1
ASSIGNMENT_DEPTH_CAP = 0.04
ASSIGNMENT_FAST_FIST_COST = 0.24
ASSIGNMENT_DT_CLAMP_MAX = 0.09

# One Euro parameter sets used by source hand tracking.
ONE_EURO_PARAMS = {
    "palm_xy": {"min_cutoff": 2.4, "beta": 23.0, "d_cutoff": 1.5},
    "palm_z": {"min_cutoff": 1.4, "beta": 9.0, "d_cutoff": 1.5},
    "tip_xy": {"min_cutoff": 2.0, "beta": 22.0, "d_cutoff": 1.5},
    "tip_z": {"min_cutoff": 1.3, "beta": 6.0, "d_cutoff": 1.5},
    "image_xy": {"min_cutoff": 1.9, "beta": 18.0, "d_cutoff": 3.0},
    "finger_xy": {"min_cutoff": 1.6, "beta": 16.0, "d_cutoff": 3.0},
}


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def smoothstep(value: float, low: float, high: float) -> float:
    if high == low:
        return 0.0
    t = clamp((value - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _as_landmarks(data: Sequence[Any] | np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(data, dtype=float)
    if arr.shape == (63,):
        arr = arr.reshape(21, 3)
    if arr.shape != (21, 3):
        raise ValueError(f"{name} must have shape (21, 3) or (63,), got {arr.shape}")
    return arr


def _vec(landmarks: np.ndarray, idx: int) -> np.ndarray:
    return landmarks[idx]


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


@dataclass(frozen=True)
class PalmReading:
    x: float
    y: float
    z: float
    u: float
    v: float
    span: float
    depth: float
    width: float
    height: float
    fx: float
    fy: float


def read_palm(
    world_landmarks: Sequence[Any] | np.ndarray,
    image_landmarks: Sequence[Any] | np.ndarray,
    frame_w: float,
    frame_h: float,
    scale: float,
    cam_offset_m: float,
) -> PalmReading | None:
    """Fit rigid palm depth from image/world landmarks.

    Uses wrist + MCP knuckles (PALM). Rejects out-of-frame/out-of-range fits.
    Returns room-space palm position (x/y/z), image center (u/v), and palm span.
    """
    world = _as_landmarks(world_landmarks, "world_landmarks")
    image = _as_landmarks(image_landmarks, "image_landmarks")
    if not np.all(np.isfinite(world)) or not np.all(np.isfinite(image)):
        return None

    palm_idx = np.array(PALM, dtype=int)
    img = image[palm_idx]
    wrld = world[palm_idx]

    u = float(np.mean(img[:, 0]))
    v = float(np.mean(img[:, 1]))
    X = float(np.mean(wrld[:, 0]))
    Y = float(np.mean(wrld[:, 1]))
    Z = float(np.mean(wrld[:, 2]))

    left = float(np.min(img[:, 0]))
    right = float(np.max(img[:, 0]))
    top = float(np.min(img[:, 1]))
    bottom = float(np.max(img[:, 1]))

    if u < -0.04 or u > 1.04 or v < -0.04 or v > 1.04:
        return None

    dx = wrld[:, 0] - X
    dy = wrld[:, 1] - Y
    num = float(np.sum((img[:, 0] - u) * frame_w * dx + (img[:, 1] - v) * frame_h * dy))
    den = float(np.sum(dx * dx + dy * dy))
    f = FOCAL_K * frame_h
    if den <= 0.0001 or num == 0:
        return None
    depth = f * den / num
    if not (depth > 0.045 and depth < 1.65):
        return None

    span = _dist(world[WRIST], world[MIDDLE_MCP])
    if span < 0.018:
        return None

    x = (0.5 - u) * frame_w * depth / f * scale
    y = (0.5 - v) * frame_h * depth / f * scale - cam_offset_m
    z = depth * scale
    return PalmReading(
        x=x,
        y=y,
        z=z,
        u=u,
        v=v,
        span=span,
        depth=depth,
        width=right - left,
        height=bottom - top,
        fx=float(image[INDEX_TIP, 0]),
        fy=float(image[INDEX_TIP, 1]),
    )


def finger_extensions(world_landmarks: Sequence[Any] | np.ndarray) -> dict[str, Any]:
    """Compute per-finger extension scores and aggregate idx/rest/open.

    Extension matches source: 0.6*reach smoothstep + 0.4*straightness smoothstep.
    """
    world = _as_landmarks(world_landmarks, "world_landmarks")
    wrist = world[WRIST]

    ext: list[float] = []
    for base_i, tip_i in FINGERS:
        pip_i = base_i + 1
        base = world[base_i]
        pip = world[pip_i]
        tip = world[tip_i]
        l = _dist(base, pip)
        r = _dist(pip, tip)
        full = _dist(base, tip)
        straight = (full * full - l * l - r * r) / max(1e-7, 2.0 * l * r)
        reach = _dist(wrist, tip) / max(0.001, _dist(wrist, base))
        score = 0.6 * smoothstep(reach, 1.06, 1.51) + 0.4 * smoothstep(straight, -0.15, 0.72)
        ext.append(float(score))

    idx = float(ext[0])
    rest = float((ext[1] + ext[2] + ext[3]) / 3.0)
    open_score = float((idx + rest * 3.0) / 4.0)
    return {"ext": ext, "idx": idx, "rest": rest, "open": open_score}


def thumb_away(world_landmarks: Sequence[Any] | np.ndarray, span: float | None = None) -> bool:
    """Source thumb-away heuristic used to reject sideways/thumb-out fists."""
    world = _as_landmarks(world_landmarks, "world_landmarks")
    if span is None:
        span = _dist(world[WRIST], world[MIDDLE_MCP])
    span = max(1e-6, float(span))
    return (
        _dist(world[THUMB_TIP], world[MIDDLE_MCP]) > 0.78 * span
        and _dist(world[THUMB_TIP], world[THUMB_MCP]) > 0.62 * span
        and _dist(world[WRIST], world[THUMB_TIP]) > 1.24 * span
    )


def classify_cue(world_landmarks: Sequence[Any] | np.ndarray) -> dict[str, Any]:
    """Classify hand cue using source thresholds.

    Returns cue plus extension metrics and spread/thumbAway flags.
    """
    world = _as_landmarks(world_landmarks, "world_landmarks")
    metrics = finger_extensions(world)
    ext = metrics["ext"]
    idx = metrics["idx"]
    rest = metrics["rest"]
    open_score = metrics["open"]
    span = _dist(world[WRIST], world[MIDDLE_MCP])
    thumb = thumb_away(world, span=span)
    spread = sum(1 for e in ext if e > 0.72) >= 3

    cue = "neutral"
    if idx > 0.64 and max(ext[1:]) < 0.47:
        cue = "point"
    elif open_score < 0.29 and idx < 0.46 and max(ext) < 0.61 and not thumb:
        cue = "fist"
    elif sum(1 for e in ext if e > 0.56) >= 3:
        cue = "open"

    return {
        "cue": cue,
        "idx": idx,
        "rest": rest,
        "open": open_score,
        "ext": ext,
        "spread": spread,
        "thumb_away": thumb,
        "span": span,
    }


def pose_wait_ms(
    cue: str,
    *,
    hand_id: str = "hand",
    is_grab: bool = False,
    was_fist: bool = False,
) -> int:
    """Pose confirmation wait (ms) from source setPose logic."""
    if hand_id == "mouse":
        return POSE_CONFIRM_MS["mouse"]
    if cue == "neutral":
        return POSE_CONFIRM_MS["neutral"]
    if is_grab:
        return POSE_CONFIRM_MS["grab_open_guard"]
    if was_fist:
        return POSE_CONFIRM_MS["fist_held"]
    if cue == "fist":
        return POSE_CONFIRM_MS["fist"]
    return POSE_CONFIRM_MS["default"]


def project_world_fingertip(
    image_landmarks: Sequence[Any] | np.ndarray,
    world_landmarks: Sequence[Any] | np.ndarray,
    frame_w: float,
    frame_h: float,
    scale: float,
    cam_offset_m: float,
    depth: float,
    palm_world_z: float,
    tip_index: int = INDEX_TIP,
) -> dict[str, float]:
    """Project an image fingertip into world/room space using palm depth fit.

    Matches source: tipZ=max(.05, depth + world_tip.z - palmZ); then pinhole unproject.
    """
    image = _as_landmarks(image_landmarks, "image_landmarks")
    world = _as_landmarks(world_landmarks, "world_landmarks")
    f = FOCAL_K * frame_h
    tip_img = image[tip_index]
    tip_world = world[tip_index]
    tip_z = max(0.05, float(depth) + float(tip_world[2]) - float(palm_world_z))
    tx = (0.5 - float(tip_img[0])) * frame_w * tip_z / f * scale
    ty = (0.5 - float(tip_img[1])) * frame_h * tip_z / f * scale - cam_offset_m
    tz = tip_z * scale
    return {"x": tx, "y": ty, "z": tz, "tip_z": tip_z}


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def assignment_cost(
    sample: Mapping[str, Any],
    track: Any,
    *,
    dt_s: float,
    old_count: int = 1,
    sample_count: int = 1,
) -> float:
    """Cost for matching one observed hand sample to an existing track.

    Port of onHands cost(): image-space predicted distance + side/depth penalties,
    with fast-fist ownership override.
    """
    if track is None:
        return ASSIGNMENT_EMPTY_COST

    id_uv = _get(track, "id_uv", _get(track, "idUV"))
    if id_uv is None:
        return ASSIGNMENT_EMPTY_COST
    du = float(_get(track, "du", 0.0))
    dv = float(_get(track, "dv", 0.0))
    side = _get(track, "side", "")
    raw_z = float(_get(_get(track, "raw", {}), "z", _get(track, "raw_z", sample.get("z", 0.0))))
    cue = _get(track, "cue")
    aimed = _get(track, "aimed")
    grab = _get(track, "grab")

    dt = clamp(float(dt_s), 0.0, ASSIGNMENT_DT_CLAMP_MAX)
    u = float(sample["u"])
    v = float(sample["v"])
    sample_side = sample.get("side", "")
    sample_z = float(sample.get("z", raw_z))
    sample_cue = sample.get("cue")

    distance = math.hypot(u - float(id_uv[0]) - dt * du, v - float(id_uv[1]) - dt * dv)
    distance += 0.0 if sample_side == side else ASSIGNMENT_SIDE_PENALTY
    distance += min(ASSIGNMENT_DEPTH_CAP, ASSIGNMENT_DEPTH_SCALE * abs(sample_z - raw_z))

    fast_fist_owner = (
        old_count == 1
        and sample_count == 1
        and ((grab and sample_cue != "open") or (sample_cue == "fist" and (cue == "fist" or aimed)))
    )
    if fast_fist_owner:
        return min(ASSIGNMENT_FAST_FIST_COST, distance)
    return distance
