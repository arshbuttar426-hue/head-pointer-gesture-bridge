from __future__ import annotations

import math
from dataclasses import dataclass, field

from .parallax_math import clamp
from .interaction import Vec3, add, dot, length, scale, sub

BOUNCE = 0.62
V_MAX = 2.4
GRAB_K = 2500.0
GRAB_C = 100.0


@dataclass
class Floater:
    position: Vec3
    radius: float
    velocity: Vec3 = (0.0, 0.0, 0.0)
    acceleration: Vec3 = (0.0, 0.0, 0.0)
    goal: Vec3 | None = None
    held: bool = False
    lift: float = 0.0
    rate: float = 0.0
    phase: float = 0.0
    spin: Vec3 = (0.0, 0.0, 0.0)
    angular: Vec3 = (0.0, 0.0, 0.0)
    mass: float = 1.0
    trail: list[Vec3] = field(default_factory=list)


def _wall_collide(item: Floater, half_width: float, half_height: float, depth: float) -> None:
    x, y, z = item.position
    vx, vy, vz = item.velocity
    r = item.radius
    if x - r < -half_width:
        x = -half_width + r
        vx = abs(vx) * BOUNCE
    elif x + r > half_width:
        x = half_width - r
        vx = -abs(vx) * BOUNCE
    if y - r < -half_height:
        y = -half_height + r
        vy = abs(vy) * BOUNCE
    elif y + r > half_height:
        y = half_height - r
        vy = -abs(vy) * BOUNCE
    if z + r > 0.10:
        z = 0.10 - r
        vz = -abs(vz) * BOUNCE
    elif z - r < -depth:
        z = -depth + r
        vz = abs(vz) * BOUNCE
    item.position = (x, y, z)
    item.velocity = (vx, vy, vz)


def step_physics(
    floaters: list[Floater],
    dt: float,
    half_width: float,
    half_height: float,
    depth: float,
    scale_factor: float = 1.0,
) -> None:
    """Port of stepPhysics(): sub-stepped integration, spring grab, collisions."""
    steps = clamp(math.ceil(dt / 0.006), 1, 8)
    h = dt / steps
    drag = math.exp(-0.5 * h)

    for _ in range(steps):
        for item in floaters:
            if item.held and item.goal is not None:
                delta = sub(item.goal, item.position)
                impulse = scale(delta, GRAB_K * h)
                denominator = 1.0 + GRAB_C * h + GRAB_K * h * h
                velocity = scale(add(item.velocity, impulse), 1.0 / denominator)
            else:
                velocity = add(item.velocity, scale(item.acceleration, h))
            velocity = (
                velocity[0],
                velocity[1]
                + math.sin(h * item.rate + item.phase) * item.lift * h,
                velocity[2],
            )
            velocity = scale(velocity, drag)
            speed = length(velocity)
            cap = V_MAX * scale_factor
            if speed > cap:
                velocity = scale(velocity, cap / speed)
            item.velocity = velocity
            item.position = add(item.position, scale(velocity, h))
            _wall_collide(item, half_width, half_height, depth)

        for index, first in enumerate(floaters):
            for second in floaters[index + 1 :]:
                if first.held or second.held:
                    continue
                delta = sub(second.position, first.position)
                distance = length(delta)
                overlap = first.radius + second.radius - distance
                if overlap <= 0.0 or distance < 1e-6:
                    continue
                normal = scale(delta, 1.0 / distance)
                total_mass = first.mass + second.mass
                correction = scale(normal, overlap / total_mass)
                first.position = sub(first.position, scale(correction, second.mass))
                second.position = add(second.position, scale(correction, first.mass))
                relative = dot(sub(second.velocity, first.velocity), normal)
                if relative >= 0.0:
                    continue
                impulse = (
                    -(1.0 + 0.8)
                    * relative
                    * first.mass
                    * second.mass
                    / total_mass
                )
                first.velocity = sub(
                    first.velocity, scale(normal, impulse / first.mass)
                )
                second.velocity = add(
                    second.velocity, scale(normal, impulse / second.mass)
                )


def reset_shapes(floaters: list[Floater]) -> None:
    for item in floaters:
        item.velocity = (0.0, 0.0, 0.0)
        item.acceleration = (0.0, 0.0, 0.0)
        item.held = False
        item.goal = None
