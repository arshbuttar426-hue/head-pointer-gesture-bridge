from __future__ import annotations

import math
from dataclasses import dataclass

from .parallax_math import clamp

Vec3 = tuple[float, float, float]


def add(a: Vec3, b: Vec3) -> Vec3:
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def sub(a: Vec3, b: Vec3) -> Vec3:
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def scale(a: Vec3, factor: float) -> Vec3:
    return a[0] * factor, a[1] * factor, a[2] * factor


def dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def length(a: Vec3) -> float:
    return math.sqrt(dot(a, a))


def normalize(a: Vec3) -> Vec3:
    size = length(a)
    return scale(a, 1.0 / size) if size > 1e-9 else (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Aim:
    direction: Vec3
    target: Vec3
    valid: bool


def guided_target(u: float, v: float, hw: float, hh: float) -> Vec3:
    """u/v are centered image offsets (0.5 - landmark), as in feedHand()."""
    return (u * hw * 3.0, v * hh * 3.0, 0.0)


def aim_ray(
    eye: Vec3,
    hand: Vec3,
    hw: float,
    hh: float,
    u: float | None = None,
    v: float | None = None,
    grabbing: bool = False,
    guided: bool = True,
) -> Aim:
    """Port of index.html aimTarget: guided uv aim or eye-through-hand ray."""
    eye_point = (eye[0], eye[1], eye[2])
    if guided:
        if u is None or v is None:
            return Aim((0.0, 0.0, -1.0), (0.0, 0.0, 0.0), False)
        target = guided_target(u, v, hw, hh)
        direction = normalize(sub(target, eye_point))
        valid = grabbing or (
            abs(target[0]) <= hw * 1.18 and abs(target[1]) <= hh * 1.18
        )
        return Aim(direction, target, valid)

    direction = normalize(sub(hand, eye_point))
    if hand[2] < 0.02 or direction[2] > -0.3:
        return Aim(direction, (0.0, 0.0, 0.0), False)
    distance = -eye_point[2] / direction[2]
    target = add(eye_point, scale(direction, distance))
    return Aim(direction, target, True)


def target_score(
    eye: Vec3,
    target: Vec3,
    direction: Vec3,
    radius: float,
    sticky: bool = False,
) -> float | None:
    """Port of the hover/selection score in aimTarget()."""
    rel = sub(target, eye)
    along = dot(rel, direction)
    perpendicular = math.sqrt(max(0.0, dot(rel, rel) - along * along))
    edge = math.atan2(max(0.0, perpendicular - radius), along)
    if edge > (0.069 if sticky else 0.052):
        return None
    return (
        0.72 * edge
        + 0.28 * math.atan2(perpendicular, along)
        + 0.001 * along
        - (0.007 if sticky else 0.0)
    )


def carry_goal(
    eye: Vec3,
    hand: Vec3,
    grab_offset: Vec3,
    anchor_z: float,
    start_z: float,
    hw: float,
    hh: float,
    radius: float,
    scale_factor: float = 1.0,
) -> Vec3:
    """Port of carry(): preserve the fist/object contact point while moving."""
    dz = hand[2] - start_z
    z = clamp(
        anchor_z + (1 if dz >= 0 else -1) * max(0.0, abs(dz) - 0.016) * 1.85,
        -0.5 * scale_factor + radius,
        0.10 * scale_factor,
    )
    projection_scale = (eye[2] - z) / max(0.05, eye[2])
    desired = add(
        eye,
        scale(sub(add(hand, grab_offset), eye), projection_scale),
    )
    return (
        clamp(desired[0], -hw + radius, hw - radius),
        clamp(desired[1], -hh + radius, hh - radius),
        z,
    )


def grab_offset(eye: Vec3, target: Vec3, hand: Vec3, hw: float, hh: float) -> Vec3:
    """Contact offset recorded at grab time (see carry() rebase)."""
    k = eye[2] / max(0.05, eye[2] - target[2])
    contact = add(
        eye,
        scale(sub(target, eye), k),
    )
    return sub(contact, hand)


@dataclass
class Force:
    acceleration: Vec3
    kick: float


def push_sweep(
    velocity: Vec3,
    direction: Vec3,
    lateral: Vec3,
    kick: float,
    guided: bool = True,
    pointing: bool = False,
    scale_factor: float = 1.0,
    now_ms: float = 0.0,
    last_kick_ms: float | None = None,
) -> Force:
    """Port of push/sweep drive with pose gating from updateForce()."""
    along = (-velocity[2] if guided else dot(velocity, direction)) + kick
    dead = 0.34 if guided else 0.22
    drive = clamp(along - (1 if along >= 0 else -1) * dead, -2.0, 2.0)
    sweep = max(
        0.0,
        1.0 - (0.47 if guided else 0.30) / max(0.001, length(lateral)),
    )
    push = scale(direction, 8.0 * (0.8 if pointing else 1.0) * drive * scale_factor)
    swept = (0.0, 0.0, 0.0) if pointing else scale(lateral, 3.5 * sweep)
    decayed = kick
    if last_kick_ms is not None:
        decayed *= math.exp(-max(0.0, now_ms - last_kick_ms) / 80.0)
    return Force(add(push, swept), decayed)


def release_throw(
    velocity: Vec3,
    release_cue_ms: float | None,
    now_ms: float,
    scale_factor: float = 1.0,
    side_release: bool = False,
) -> Vec3 | None:
    """A throw needs a fresh confirmed open hand or a side-view release."""
    if release_cue_ms is None or now_ms - release_cue_ms > 155:
        return None
    if not side_release and length(velocity) <= 0.23 * scale_factor:
        return None
    return scale(velocity, 0.88)


HAND_GRACE_MS = 380.0
HOLD_GRACE_MS = 535.0

_POSE_WAITS_MS = {
    "neutral": 100.0,
    "grab": 44.0,
    "fist": 31.0,
    "open": 29.0,
    "point": 20.0,
    "spread": 20.0,
}


def pose_wait_ms(pose: str, mouse: bool = False) -> float:
    if mouse:
        return 0.0
    return _POSE_WAITS_MS.get(pose, 20.0)


def pointer_fresh(now_ms: float, seen_ms: float, grabbing: bool = False) -> bool:
    grace = HOLD_GRACE_MS if grabbing else HAND_GRACE_MS
    return now_ms - seen_ms <= grace


def thrust_deadzone(along: float, guided: bool = True) -> float:
    dead = 0.34 if guided else 0.22
    sign = 1.0 if along >= 0.0 else -1.0
    return clamp(along - sign * dead, -2.0, 2.0)


def finger_openness(extensions: list[float]) -> float:
    """open = (idx + rest*3)/4, matching setPose()."""
    if not extensions:
        return 0.0
    idx = extensions[0]
    rest = sum(extensions[1:]) / max(1, len(extensions) - 1)
    return (idx + rest * 3.0) / 4.0


def cue_from_extensions(extensions: list[float], thumb_away: bool = False) -> str:
    if len(extensions) < 4:
        return "neutral"
    idx = extensions[0]
    rest = extensions[1:]
    ext = finger_openness(extensions)
    if idx > 0.64 and max(rest) < 0.47:
        return "point"
    if ext < 0.29 and idx < 0.46 and max(extensions) < 0.61 and not thumb_away:
        return "fist"
    # Test the wider pose first: a spread hand also counts as three open
    # fingers, so the other order would make "spread" unreachable.
    if sum(value > 0.72 for value in extensions) >= 3:
        return "spread"
    if sum(value > 0.56 for value in extensions) >= 3:
        return "open"
    return "neutral"
