from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .config import Settings
from .head_mouse import PointerRange

NDC = Tuple[float, float]

# The thin line the user follows: from the centre, out to the left edge, then
# around the frame clockwise, and back to the centre.
GUIDE_PATH: Tuple[NDC, ...] = (
    (0.0, 0.0),
    (-0.85, 0.0),
    (-0.85, 0.85),
    (0.85, 0.85),
    (0.85, -0.85),
    (-0.85, -0.85),
    (-0.85, 0.0),
    (0.0, 0.0),
)

MIN_SAMPLES = 30
MIN_EDGE_SPAN = 0.02
# The cursor counts as "on the line" when it is this close to the ball,
# as a share of the longer screen side.
ON_PATH_FRACTION = 0.05


@dataclass(frozen=True)
class GuidePlan:
    countdown_s: float = 3.0
    speed: float = 0.4  # NDC units per second along the path
    path: Sequence[NDC] = GUIDE_PATH

    def segment_lengths(self) -> List[float]:
        lengths = []
        for start, end in zip(self.path, self.path[1:]):
            lengths.append(math.dist(start, end))
        return lengths

    def total_length(self) -> float:
        return sum(self.segment_lengths())

    def total_s(self) -> float:
        return self.total_length() / max(self.speed, 1e-6)

    def point_at_distance(self, distance: float) -> Optional[NDC]:
        if distance < 0.0:
            return None
        remaining = distance
        for (start, end), length in zip(zip(self.path, self.path[1:]), self.segment_lengths()):
            if remaining <= length or length < 1e-9:
                ratio = 0.0 if length < 1e-9 else remaining / length
                return (
                    start[0] + (end[0] - start[0]) * ratio,
                    start[1] + (end[1] - start[1]) * ratio,
                )
            remaining -= length
        return None

    def target_at(self, elapsed_s: float) -> Optional[NDC]:
        """Target for the whole run, or None when the run is over."""
        if elapsed_s >= self.countdown_s + self.total_s():
            return None
        if elapsed_s < self.countdown_s:
            return self.path[0]
        return self.point_at_distance((elapsed_s - self.countdown_s) * self.speed)

    def progress(self, elapsed_s: float) -> float:
        if elapsed_s < self.countdown_s:
            return 0.0
        return max(0.0, min(1.0, (elapsed_s - self.countdown_s) / max(self.total_s(), 1e-6)))

    def on_path_px(self, size_px: Tuple[int, int]) -> float:
        return ON_PATH_FRACTION * max(size_px)


@dataclass
class Progress:
    """The ball only moves while the cursor is on the line.

    Every accepted sample then pairs a nose point with the ball position at a
    moment when the cursor was on the ball, which keeps the data clean.
    """

    distance: float = 0.0
    on_path: bool = False
    stopped_s: float = 0.0

    def target(self, plan: GuidePlan) -> NDC:
        point = plan.point_at_distance(self.distance)
        return plan.path[0] if point is None else point

    def advance(
        self,
        plan: GuidePlan,
        error_px: float,
        tolerance_px: float,
        dt_s: float,
    ) -> float:
        self.on_path = error_px <= tolerance_px
        if self.on_path:
            self.distance = min(
                plan.total_length(), self.distance + plan.speed * max(dt_s, 0.0)
            )
            self.stopped_s = 0.0
        else:
            self.stopped_s += max(dt_s, 0.0)
        return self.distance

    def done(self, plan: GuidePlan) -> bool:
        return self.distance >= plan.total_length() - 1e-9

    def progress(self, plan: GuidePlan) -> float:
        return max(0.0, min(1.0, self.distance / max(plan.total_length(), 1e-6)))


def ndc_to_px(point: NDC, size_px: Tuple[int, int]) -> Tuple[float, float]:
    width, height = size_px
    return (point[0] + 1.0) / 2.0 * width, (1.0 - point[1]) / 2.0 * height


def error_px(
    point_px: Tuple[float, float], target: NDC, size_px: Tuple[int, int]
) -> float:
    target_px = ndc_to_px(target, size_px)
    return math.hypot(point_px[0] - target_px[0], point_px[1] - target_px[1])


@dataclass(frozen=True)
class FitSample:
    nose_x: float
    nose_y: float
    target_x: float
    target_y: float
    error_px: float


@dataclass(frozen=True)
class AxisFit:
    slope: float
    offset: float
    rms_ndc: float

    def apply(self, value: float) -> float:
        return self.slope * value + self.offset


def fit_axis(values: Sequence[float], targets: Sequence[float]) -> Optional[AxisFit]:
    """Least squares fit of target = slope * nose + offset."""
    count = len(values)
    if count < 3 or len(targets) != count:
        return None
    if not all(math.isfinite(number) for number in (*values, *targets)):
        return None
    mean_value = sum(values) / count
    mean_target = sum(targets) / count
    variance = sum((value - mean_value) ** 2 for value in values)
    if variance < 1e-12:
        return None
    slope = (
        sum((value - mean_value) * (target - mean_target) for value, target in zip(values, targets))
        / variance
    )
    if abs(slope) < 1e-6:
        return None
    offset = mean_target - slope * mean_value
    if not (math.isfinite(slope) and math.isfinite(offset)):
        return None
    rms = math.sqrt(
        sum((target - (slope * value + offset)) ** 2 for value, target in zip(values, targets))
        / count
    )
    return AxisFit(slope, offset, rms)


def _rms_px(
    predictions: Sequence[NDC], targets: Sequence[NDC], size_px: Tuple[int, int]
) -> float:
    if not predictions:
        return 0.0
    total = 0.0
    for predicted, target in zip(predictions, targets):
        predicted_px = ndc_to_px(predicted, size_px)
        target_px = ndc_to_px(target, size_px)
        total += (predicted_px[0] - target_px[0]) ** 2 + (predicted_px[1] - target_px[1]) ** 2
    return math.sqrt(total / len(predictions))


@dataclass(frozen=True)
class MapSuggestion:
    head_left_x: float
    head_right_x: float
    head_up_y: float
    head_down_y: float
    center_x: float
    center_y: float
    rms_before_px: float
    rms_after_px: float
    used_samples: int
    total_samples: int


def suggest_map(
    samples: Sequence[FitSample],
    settings: Settings,
    size_px: Tuple[int, int],
    tolerance_px: float,
) -> Optional[MapSuggestion]:
    """Fit the nose-to-screen map from the guided run.

    Only samples where the cursor stayed close to the path are used, and only
    samples with finite numbers: one bad landmark must not poison the fit.
    """
    usable = [
        sample
        for sample in samples
        if sample.error_px <= tolerance_px and _sample_ok(sample)
    ]
    if len(usable) < MIN_SAMPLES:
        return None

    fit_x = fit_axis([sample.nose_x for sample in usable], [sample.target_x for sample in usable])
    fit_y = fit_axis([sample.nose_y for sample in usable], [sample.target_y for sample in usable])
    if fit_x is None or fit_y is None:
        return None
    if not all(
        math.isfinite(number)
        for number in (fit_x.slope, fit_x.offset, fit_y.slope, fit_y.offset)
    ):
        return None

    current = PointerRange(
        head_left_x=settings.head_left_x,
        head_right_x=settings.head_right_x,
        head_up_y=settings.head_up_y,
        head_down_y=settings.head_down_y,
        center_x=settings.nose_center_x,
        center_y=settings.nose_center_y,
    )
    before = []
    for sample in usable:
        u, v = current.unit_position(sample.nose_x, sample.nose_y)
        before.append((u * 2.0 - 1.0, v * 2.0 - 1.0))
    targets = [(sample.target_x, sample.target_y) for sample in usable]

    return MapSuggestion(
        head_left_x=(-1.0 - fit_x.offset) / fit_x.slope,
        head_right_x=(1.0 - fit_x.offset) / fit_x.slope,
        head_up_y=(1.0 - fit_y.offset) / fit_y.slope,
        head_down_y=(-1.0 - fit_y.offset) / fit_y.slope,
        center_x=(0.0 - fit_x.offset) / fit_x.slope,
        center_y=(0.0 - fit_y.offset) / fit_y.slope,
        rms_before_px=_rms_px(before, targets, size_px),
        rms_after_px=_rms_px(
            [(fit_x.apply(sample.nose_x), fit_y.apply(sample.nose_y)) for sample in usable],
            targets,
            size_px,
        ),
        used_samples=len(usable),
        total_samples=len(samples),
    )


def apply_suggestion(settings: Settings, suggestion: MapSuggestion) -> None:
    settings.head_left_x = suggestion.head_left_x
    settings.head_right_x = suggestion.head_right_x
    settings.head_up_y = suggestion.head_up_y
    settings.head_down_y = suggestion.head_down_y
    settings.nose_center_x = suggestion.center_x
    settings.nose_center_y = suggestion.center_y


def _sample_ok(sample: FitSample) -> bool:
    return all(
        math.isfinite(number)
        for number in (
            sample.nose_x,
            sample.nose_y,
            sample.target_x,
            sample.target_y,
            sample.error_px,
        )
    )


def span_ok(suggestion: MapSuggestion) -> bool:
    """The new map must be usable: a real span, with the centre inside it.

    Without the centre check a fit on noisy data can place both edges on one
    side of the centre, and the pointer then runs backwards.
    """
    values = (
        suggestion.head_left_x,
        suggestion.head_right_x,
        suggestion.head_up_y,
        suggestion.head_down_y,
        suggestion.center_x,
        suggestion.center_y,
    )
    if not all(math.isfinite(number) for number in values):
        return False
    span_x = abs(suggestion.head_right_x - suggestion.head_left_x)
    span_y = abs(suggestion.head_up_y - suggestion.head_down_y)
    if span_x < MIN_EDGE_SPAN or span_y < MIN_EDGE_SPAN:
        return False
    inside_x = (
        min(suggestion.head_left_x, suggestion.head_right_x)
        < suggestion.center_x
        < max(suggestion.head_left_x, suggestion.head_right_x)
    )
    inside_y = (
        min(suggestion.head_up_y, suggestion.head_down_y)
        < suggestion.center_y
        < max(suggestion.head_up_y, suggestion.head_down_y)
    )
    return inside_x and inside_y
