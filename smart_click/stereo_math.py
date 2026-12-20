from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence

FOCAL = 1.25  # approximate focal length in image heights
EYE_CORNER_INDICES = (33, 133, 362, 263)


def _mean(values: Iterable[float]) -> float:
    vals = list(values)
    return sum(vals) / len(vals)


def _median(values: Sequence[float]) -> float:
    vals = sorted(float(v) for v in values)
    n = len(vals)
    if n == 0:
        raise ValueError("median() arg is an empty sequence")
    return (vals[n // 2] + vals[(n - 1) // 2]) / 2.0


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _coerce_point(point: Any) -> tuple[float, float]:
    if isinstance(point, dict):
        x, y = point["x"], point["y"]
    else:
        x, y = point.x, point.y
    return float(x), float(y)


@dataclass(frozen=True)
class Observation:
    rays: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]
    x: float
    y: float
    span: float
    roll: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StereoRig:
    baseline: float
    zoom: float
    order: int
    focus: float
    angle: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    width: float = 0.0
    residual: float = 0.0
    x0: float = 0.0
    y0: float = 0.0
    z0: float = 0.0
    range_mm: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StereoRig":
        return cls(
            baseline=float(data["baseline"]),
            zoom=float(data["zoom"]),
            order=int(data["order"]),
            focus=float(data["focus"]),
            angle=float(data.get("angle", 0.0)),
            pitch=float(data.get("pitch", 0.0)),
            yaw=float(data.get("yaw", 0.0)),
            width=float(data.get("width", 0.0)),
            residual=float(data.get("residual", 0.0)),
            x0=float(data.get("x0", 0.0)),
            y0=float(data.get("y0", 0.0)),
            z0=float(data.get("z0", 0.0)),
            range_mm=None if data.get("range_mm") is None else float(data["range_mm"]),
        )


@dataclass(frozen=True)
class Intersection:
    x: float
    y: float
    z: float
    width: float
    residual: float
    disparity: float
    spread: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SolvedPoint:
    x: float
    y: float
    z: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TimedObservation:
    view: Observation
    time: float | None = None
    present: float | None = None
    points: Any = None


def observe(points: Sequence[Any] | None, width: float, height: float, *, focal: float = FOCAL) -> Observation | None:
    """Build an Observation from paired normalized eye-corner landmarks.

    Uses MediaPipe face-mesh indices 33, 133, 362, 263 (left outer/inner, right inner/outer).
    """
    if points is None or not (width > 0 and height > 0 and focal > 0):
        return None
    rays: list[tuple[float, float]] = []
    for index in EYE_CORNER_INDICES:
        try:
            point = points[index]
        except Exception:
            return None
        if point is None:
            return None
        try:
            x, y = _coerce_point(point)
        except Exception:
            return None
        if not (0.005 < x < 0.995 and 0.005 < y < 0.995):
            return None
        rays.append(((x - 0.5) * width / height / focal, (0.5 - y) / focal))
    return describe(rays)


def describe(rays: Sequence[Sequence[float]]) -> Observation | None:
    """Describe 4 eye-corner rays as center/span/roll."""
    if len(rays) != 4:
        return None
    pts = tuple((float(p[0]), float(p[1])) for p in rays)
    x = _mean(p[0] for p in pts)
    y = _mean(p[1] for p in pts)
    dx = (pts[2][0] + pts[3][0] - pts[0][0] - pts[1][0]) / 2.0
    dy = (pts[2][1] + pts[3][1] - pts[0][1] - pts[1][1]) / 2.0
    span = math.hypot(dx, dy)
    if not (0.016 < span < 0.40):
        return None
    return Observation(rays=pts, x=x, y=y, span=span, roll=math.atan2(dy, dx))


def rectify(observation: Observation, angle_deg: float, zoom: float) -> Observation | None:
    """Apply symmetric toe-in/zoom rectification to an observation."""
    if zoom == 0:
        return None
    angle = math.radians(float(angle_deg))
    c = math.cos(angle)
    s = math.sin(angle)
    rectified: list[tuple[float, float]] = []
    for x, y in observation.rays:
        forward = -s * x + c * zoom
        if forward == 0:
            return None
        rectified.append(((x * c + s * zoom) / forward, y / forward))
    return describe(rectified)


def _rig_get(rig: StereoRig | dict[str, Any], name: str) -> Any:
    if isinstance(rig, dict):
        return rig[name]
    return getattr(rig, name)


def intersect(pair: Sequence[Observation | None] | None, rig: StereoRig | dict[str, Any]) -> Intersection | None:
    """Intersect two rectified camera observations into a 3D point."""
    if pair is None or len(pair) != 2 or pair[0] is None or pair[1] is None:
        return None
    a_obs, b_obs = pair[0], pair[1]
    assert a_obs is not None and b_obs is not None
    order = int(_rig_get(rig, "order"))
    angle = float(_rig_get(rig, "angle"))
    zoom = float(_rig_get(rig, "zoom"))
    focus = float(_rig_get(rig, "focus"))
    baseline = float(_rig_get(rig, "baseline"))
    if zoom <= 0 or focus <= 0 or abs(order) != 1:
        return None
    a = rectify(a_obs, order * angle, focus / math.sqrt(zoom))
    b = rectify(b_obs, -order * angle, focus * math.sqrt(zoom))
    if a is None or b is None or abs(a.roll - b.roll) > 0.22:
        return None
    disparity = order * (a.x - b.x)
    if not (disparity > 0.012):
        return None
    z = baseline / disparity
    if not (0.155 < z < 3.0):
        return None
    width = (a.span + b.span) * z / 2.0
    residual = a.y - b.y
    spread = max(abs(order * (a.rays[i][0] - b.rays[i][0]) - disparity) for i in range(4))
    if spread > 0.027 + 0.15 * disparity:
        return None
    return Intersection(
        x=-(a.x + b.x) * z / 2.0,
        y=(a.y + b.y) * z / 2.0,
        z=z,
        width=width,
        residual=residual,
        disparity=disparity,
        spread=spread,
    )


def fit(
    near_pair: Sequence[Observation | None] | None,
    far_pair: Sequence[Observation | None] | None,
    baseline_m: float = 0.25,
    range_mm: float | None = None,
) -> StereoRig | None:
    """Fit a symmetric stereo rig from near/far paired observations.

    baseline_m in meters (source expects mm argument; we accept meters directly and also
    tolerate mm-like values >3 via a small heuristic in fit_mm).
    """
    if not (0.04 <= baseline_m <= 0.45):
        return None
    if near_pair is None or far_pair is None or len(near_pair) != 2 or len(far_pair) != 2:
        return None
    n0, n1 = near_pair
    f0, f1 = far_pair
    if n0 is None or n1 is None or f0 is None or f1 is None:
        return None

    def ratio(pair: Sequence[Observation]) -> float:
        return pair[1].span / pair[0].span

    r_near = ratio((n0, n1))
    r_far = ratio((f0, f1))
    zoom = math.sqrt(r_near * r_far)
    if not (0.77 < zoom < 1.30) or abs(r_near - r_far) > 0.105:
        return None
    if (n0.span / f0.span) < 1.14 or (n1.span / f1.span) < 1.14:
        return None
    delta = (n0.x - n1.x / zoom) - (f0.x - f1.x / zoom)
    if abs(delta) < 0.017:
        return None

    order = 1 if delta >= 0 else -1
    best: dict[str, Any] | None = None
    best_cost = math.inf
    # 1.5° is a weak prior, not a fixed pose.
    for i in range(-80, 241):
        angle = i / 40.0
        c = {"baseline": baseline_m, "zoom": zoom, "order": order, "focus": 1.0, "angle": angle}
        a = intersect((n0, n1), c)
        b = intersect((f0, f1), c)
        if a is None or b is None:
            continue
        if (b.z - a.z) < 0.105 or abs(a.residual - b.residual) > 0.025:
            continue
        error = abs(math.log(a.width / b.width)) + 0.00045 * abs(1.5 - angle)
        if error < best_cost:
            best_cost = error
            best = {"c": c, "a": a, "b": b}

    if best is None or best_cost > 0.05:
        return None

    c = best["c"]
    a = best["a"]
    b = best["b"]
    angle = float(c["angle"])
    focus = 1.0

    if range_mm is not None and range_mm != 0:
        # The baseline fixes transverse scale. A measured near range, if given,
        # additionally resolves uncertainty in the webcams' common focal length.
        depth = math.sqrt((range_mm / 1000.0) ** 2 - a.x * a.x - a.y * a.y)
        focus = depth / a.z
        if not (200 < range_mm < 2200 and 0.63 < focus < 1.64):
            return None
        angle = math.degrees(math.atan(math.tan(math.radians(angle)) / focus))
        c2 = {"baseline": baseline_m, "zoom": zoom, "order": order, "focus": focus, "angle": angle}
        a2 = intersect((n0, n1), c2)
        b2 = intersect((f0, f1), c2)
        if a2 is None or b2 is None:
            return None
        a, b = a2, b2
        c = c2

    pitch = math.atan2(b.y - a.y, b.z - a.z)
    yaw = math.atan2(b.x - a.x, math.hypot(b.z - a.z, b.y - a.y))
    width = (a.width + b.width) / 2.0
    if abs(pitch) > 0.79 or abs(yaw) > 0.55 or width < 0.032 or width > 0.096 or abs(a.residual) > 0.20:
        return None

    return StereoRig(
        baseline=baseline_m,
        zoom=zoom,
        order=order,
        focus=focus,
        angle=angle,
        pitch=pitch,
        yaw=yaw,
        width=width,
        residual=(a.residual + b.residual) / 2.0,
        x0=a.x,
        y0=a.y,
        z0=a.z,
        range_mm=None if range_mm in (None, 0) else float(range_mm),
    )


def fit_mm(
    near_pair: Sequence[Observation | None] | None,
    far_pair: Sequence[Observation | None] | None,
    baseline_mm: float,
    range_mm: float | None = None,
) -> StereoRig | None:
    """Source-compatible fit taking baseline in millimeters."""
    if not _is_finite_number(baseline_mm):
        return None
    return fit(near_pair, far_pair, baseline_m=float(baseline_mm) / 1000.0, range_mm=range_mm)


def solve(point_pair: Sequence[Observation | None] | None, rig: StereoRig | dict[str, Any] | None) -> SolvedPoint | None:
    """Solve a calibrated pair into leveled camera-space coordinates."""
    if rig is None:
        return None
    pt = intersect(point_pair, rig)
    if pt is None:
        return None
    residual0 = float(_rig_get(rig, "residual"))
    width0 = float(_rig_get(rig, "width"))
    if abs(pt.residual - residual0) > 0.026 or abs(pt.width / width0 - 1.0) > 0.235:
        return None
    pitch = float(_rig_get(rig, "pitch"))
    yaw = float(_rig_get(rig, "yaw"))
    x0 = float(_rig_get(rig, "x0"))
    y0 = float(_rig_get(rig, "y0"))
    z0 = float(_rig_get(rig, "z0"))
    cp = math.cos(pitch)
    sp = math.sin(pitch)
    ca = math.cos(yaw)
    sa = math.sin(yaw)
    dx = pt.x - x0
    dy = pt.y - y0
    dz = pt.z - z0
    depth = cp * dz + sp * dy
    # Signed distance from the calibrated level line survives a simultaneous duck and roll.
    y = cp * dy - sp * dz
    x = ca * dx - sa * depth
    z = ca * (cp * pt.z + sp * pt.y) + sa * pt.x
    if not (all(math.isfinite(v) for v in (x, y, z)) and 0.17 < z < 2.65):
        return None
    return SolvedPoint(x=x, y=y, z=z)


# --- timing / alignment / stability helpers ---

def skew(a: TimedObservation | dict[str, Any], b: TimedObservation | dict[str, Any]) -> float:
    """Return timestamp skew (a-b) using capture time, falling back to present time."""
    def get(obj: Any, name: str) -> Any:
        return obj[name] if isinstance(obj, dict) else getattr(obj, name)

    at = get(a, "time")
    bt = get(b, "time")
    if _is_finite_number(at) and _is_finite_number(bt):
        return float(at) - float(bt)
    ap = get(a, "present")
    bp = get(b, "present")
    if _is_finite_number(ap) and _is_finite_number(bp):
        return float(ap) - float(bp)
    return float("nan")


def compatible(
    a: TimedObservation | dict[str, Any],
    b: TimedObservation | dict[str, Any],
    previous: Sequence[TimedObservation | dict[str, Any] | None] | None = None,
    *,
    max_direct_ms: float = 24.0,
    max_interp_ms: float = 54.0,
    max_span_ms: float = 134.0,
) -> bool:
    """Check whether two frames are close enough in time to pair.

    Direct pair: <=24ms skew. Interpolated pair: up to 54ms when the newer frame's
    timestamp lies between two good samples of the same stream (span >= |dt| and <=134ms).
    """
    dt = skew(a, b)
    if not math.isfinite(dt):
        return False
    if abs(dt) <= max_direct_ms:
        return True
    index = 0 if dt > 0 else 1
    prev = None
    if previous is not None and len(previous) > index:
        prev = previous[index]
    if prev is None or abs(dt) > max_interp_ms:
        return False
    newer = a if index == 0 else b
    span = skew(newer, prev)
    return math.isfinite(span) and span >= abs(dt) and span <= max_span_ms


def align(
    frames: Sequence[TimedObservation | dict[str, Any]],
    previous: Sequence[TimedObservation | dict[str, Any] | None] | None = None,
    *,
    max_interp_ms: float = 54.0,
    max_span_ms: float = 134.0,
) -> tuple[Observation | None, Observation | None]:
    """Return a pair of observations aligned by linear interpolation when needed.

    Interpolates the newer observation back to the older one's timestamp only when that
    time lies between two good samples of the same stream.
    """
    if len(frames) != 2:
        raise ValueError("align() expects exactly 2 frames")
    a, b = frames

    def get(obj: Any, name: str) -> Any:
        return obj[name] if isinstance(obj, dict) else getattr(obj, name)

    out: list[Observation | None] = [get(a, "view"), get(b, "view")]
    dt = skew(a, b)
    if not math.isfinite(dt) or abs(dt) <= 1.0:
        return out[0], out[1]
    index = 0 if dt > 0 else 1
    if previous is None or len(previous) <= index or previous[index] is None:
        return out[0], out[1]
    now = a if index == 0 else b
    last = previous[index]
    span = skew(now, last)
    if not (math.isfinite(span) and span >= abs(dt) and span <= max_span_ms and abs(dt) <= max_interp_ms):
        return out[0], out[1]
    k = abs(dt) / span
    now_view = get(now, "view")
    last_view = get(last, "view")
    interp_rays = [
        (
            now_view.rays[j][0] + k * (last_view.rays[j][0] - now_view.rays[j][0]),
            now_view.rays[j][1] + k * (last_view.rays[j][1] - now_view.rays[j][1]),
        )
        for j in range(4)
    ]
    out[index] = describe(interp_rays)
    return out[0], out[1]


def steady_pair(
    samples: Sequence[tuple[Sequence[Observation | None], float] | dict[str, Any]],
    *,
    min_samples: int = 7,
    min_duration_ms: float = 490.0,
    max_window_ms: float = 1250.0,
) -> tuple[Observation, Observation] | None:
    """Return median-stable averaged pair over a recent window, or None.

    samples items may be (pair, t_ms) or {"pair": pair, "t": t_ms}.
    Applies the source's stability gates (position/span drift) and returns averaged rays.
    """
    if len(samples) < min_samples:
        # Still allow if caller passed exact qualifying window in order; we'll check below.
        pass
    # normalize
    norm: list[tuple[tuple[Observation, Observation], float]] = []
    for item in samples:
        if isinstance(item, dict):
            pair = item["pair"]
            t = float(item["t"])
        else:
            pair, t = item[0], float(item[1])
        if pair is None or len(pair) != 2 or pair[0] is None or pair[1] is None:
            continue
        norm.append(((pair[0], pair[1]), t))
    if len(norm) < min_samples:
        return None
    norm.sort(key=lambda r: r[1])
    # mirror the JS window trimming behavior on the provided sequence
    a = norm[:]
    t = a[-1][1]
    while len(a) > 1 and ((t - a[0][1] > max_window_ms) or (len(a) > min_samples and (t - a[1][1]) >= min_duration_ms)):
        a.pop(0)
    if len(a) < min_samples or (t - a[0][1]) < min_duration_ms:
        return None

    averaged: list[Observation] = []
    for side in range(2):
        obs_list = [r[0][side] for r in a]
        x_range = max(o.x for o in obs_list) - min(o.x for o in obs_list)
        y_range = max(o.y for o in obs_list) - min(o.y for o in obs_list)
        span0 = obs_list[0].span
        span_range = max(o.span for o in obs_list) - min(o.span for o in obs_list)
        if x_range > 0.015 or y_range > 0.016 or span_range > span0 * 0.085:
            return None
        rays = tuple(
            (
                _median([o.rays[i][0] for o in obs_list]),
                _median([o.rays[i][1] for o in obs_list]),
            )
            for i in range(4)
        )
        sample = describe(rays)
        if sample is None:
            return None
        averaged.append(sample)
    return averaged[0], averaged[1]


def frame_is_fresh(frame_present: float, now: float, *, max_age_ms: float = 150.0) -> bool:
    """Match the source's late-frame guard: drop/use-timeout when older than 150ms."""
    return (now - frame_present) <= max_age_ms


def validate_profile(data: dict[str, Any]) -> bool:
    """Validate a saved stereo profile dict (source-compatible constraints)."""
    required = ["angle", "order", "baseline", "focus", "zoom", "width", "residual", "pitch", "yaw", "x0", "y0", "z0"]
    if not all(k in data for k in required):
        return False
    if not all(_is_finite_number(data[k]) for k in required):
        return False
    order = int(data["order"])
    baseline = float(data["baseline"])
    zoom = float(data["zoom"])
    focus = float(data["focus"])
    if abs(order) != 1:
        return False
    if not (0.04 <= baseline <= 0.45):
        return False
    if not (zoom > 0 and focus > 0):
        return False
    # optional range
    if "range" in data and data["range"] not in (None, "", 0):
        if not _is_finite_number(data["range"]):
            return False
    return True
