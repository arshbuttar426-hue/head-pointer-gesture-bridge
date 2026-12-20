from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from .hand_math import FOCAL_K
from .parallax_math import clamp


@dataclass
class SideSample:
    u: float
    v: float
    cue: str
    t: float
    vz: float
    vy: float
    seq: int
    scale: float
    votes: int
    frames: int
    z: float
    y: float
    closed: float
    began: float
    launch: Optional[dict[str, float]] = None


@dataclass
class ReachLock:
    seq: int
    at: float
    base: float
    anchor: float
    z: float
    t: float
    closed: bool = False


class SideReach:
    """Port of index.html reach/side-camera subsystem (lines 2254-2409).

    A third, side-mounted camera supplies depth/reach for the front hand. It
    never creates its own head or hand target.
    """

    def __init__(self, side: float = 1.0, gain: float = 1.0):
        self.side = 1.0 if side >= 0 else -1.0
        self.gain = clamp(gain, 0.3, 2.5)
        self.last: SideSample | None = None
        self.seq = 0
        self.owner: object | None = None
        self.paired_at = -1e9

    def reset_link(self) -> None:
        self.owner = None
        self.paired_at = -1e9

    def accept(
        self,
        u: float,
        v: float,
        depth_z: float,
        cue: str,
        t: float,
        aspect: float,
        spread: bool = False,
    ) -> SideSample | None:
        """Port of acceptSide(): continuous motion is integrated from contact."""
        previous = self.last
        if previous and t <= previous.t:
            return None
        dt = (t - previous.t) / 1000.0 if previous else 0.0
        cue = "neutral" if cue == "open" and spread else cue
        width = clamp(depth_z * aspect / FOCAL_K, 0.54, 1.75)
        du = u - (previous.u if previous else u)
        dv = v - (previous.v if previous else v)
        continuous = (
            dt > 0.009
            and dt <= 0.218
            and math.hypot(du, dv / aspect) * width < 0.048 + dt * 3.45
            and abs(du) < 0.33
        )
        if not continuous:
            if previous:
                self.reset_link()
            self.seq += 1
        scale = (
            previous.scale + (width - previous.scale) * 0.06
            if continuous
            else width
        )
        dz = self.side * du * scale * self.gain
        dy = -dv * scale / aspect * self.gain
        changed = continuous and previous.cue != cue

        def velocity(value: float, old: float) -> float:
            if not continuous:
                return 0.0
            return clamp(value / dt * 0.76 + old * 0.24, -2.35, 2.35)

        vz = previous.vz * 0.45 if changed and abs(dz) < 0.038 else velocity(
            dz, previous.vz if previous else 0.0
        )
        vy = velocity(dy, previous.vy if previous else 0.0)
        sample = SideSample(
            u=u,
            v=v,
            cue=cue,
            t=t,
            vz=vz,
            vy=vy,
            seq=self.seq,
            scale=scale,
            votes=previous.votes + 1 if continuous and not changed else 1,
            frames=previous.frames + 1 if continuous else 1,
            z=previous.z + dz if continuous else 0.0,
            y=previous.y + dy if continuous else 0.0,
            closed=t if cue == "fist" else previous.closed if continuous else -1e9,
            began=previous.began if continuous and not changed else t,
            launch=previous.launch if continuous else None,
        )
        if continuous and cue == "open" and changed:
            launch_z = (
                vz
                if abs(dz) > 0.04 and (dz > 0) == (previous.vz > 0)
                else previous.vz
            )
            launch_y = (
                vy
                if abs(dy) > 0.036 and (dy > 0) == (previous.vy > 0)
                else previous.vy
            )
            sample.launch = {"at": t, "z": launch_z, "y": launch_y}
        elif cue != "open":
            sample.launch = None
        self.last = sample
        return sample

    def match(
        self,
        now: float,
        front: dict[object, dict[str, float]],
        face_guarded: bool = False,
        aim_mode: str = "guided",
    ) -> object | None:
        """Port of matchReach(): pair exactly one fresh front hand."""
        sample = self.last
        if (
            sample is None
            or now - sample.t > 215
            or sample.frames < 2
            or face_guarded
            or aim_mode == "sightline"
        ):
            if sample and (face_guarded or now - sample.t > 225):
                self.reset_link()
            return self.owner
        fresh = [
            key
            for key, hand in front.items()
            if hand.get("id_uv")
            and (
                now - hand.get("seen", -1e9) < 145
                or hand.get("grab")
                or (
                    key == self.owner
                    and hand.get("aimed")
                    and now - hand.get("aimed_at", -1e9) < 245
                )
            )
        ]
        if len(fresh) != 1:
            if self.owner:
                self.reset_link()
            return None
        hand = fresh[0]
        details = front[hand]
        if hand != self.owner:
            if self.owner:
                self.reset_link()
                return None
            if (
                abs(details.get("t_ms", now) - sample.t) > 160
                or (details.get("cue") == "fist" and sample.cue == "open")
                or (details.get("cue") == "open" and sample.cue == "fist")
            ):
                return None
            self.owner = hand
        if (
            now - details.get("seen", -1e9) < 155
            or details.get("grab")
            or now - details.get("aimed_at", -1e9) < 245
        ):
            self.paired_at = now
        return self.owner

    def linked(
        self,
        hand: object,
        now: float,
        face_guarded: bool = False,
        aim_mode: str = "guided",
    ) -> SideSample | None:
        sample = self.last
        if not (
            sample
            and hand == self.owner
            and now - sample.t <= 204
            and now >= sample.t - 30
            and now - self.paired_at < 220
            and aim_mode == "guided"
            and not face_guarded
        ):
            return None
        return sample

    def grip_grace(self, grabbing: bool, linked_closed: bool = False) -> float:
        if not grabbing:
            return 380.0
        return 760.0 if linked_closed else 535.0

    def blended_depth(
        self,
        lock: ReachLock | None,
        sample: SideSample,
        now: float,
        anchor_z: float,
    ) -> tuple[float, ReachLock]:
        """Port of blendedReach(): ease depth at display rate."""
        if lock is None or lock.seq != sample.seq:
            lock = ReachLock(
                seq=sample.seq,
                at=now,
                base=sample.z,
                anchor=anchor_z,
                z=anchor_z,
                t=now,
            )
        if sample.cue == "fist":
            lock.closed = True
        dz = sample.z - lock.base
        target = lock.anchor + (1 if dz >= 0 else -1) * max(
            0.0, abs(dz) - 0.011
        ) * 1.45
        dt = clamp((now - lock.t) / 1000.0, 0.0, 0.05)
        lock.t = now
        lock.z += clamp(
            (target - lock.z) * (1.0 - math.exp(-dt / 0.052)),
            -2.0 * dt,
            2.0 * dt,
        )
        return lock.z, lock

    def cover_y(
        self,
        sample: SideSample,
        lock: ReachLock,
        goal_y: float,
        reference_y: float,
        reference_goal_y: float,
        hh: float,
        radius: float,
        dt: float,
    ) -> float:
        """Port of coverWithSide() vertical carry."""
        destination = clamp(
            reference_goal_y + (sample.y - reference_y) * 1.1,
            -hh + radius,
            hh - radius,
        )
        return goal_y + (destination - goal_y) * (1.0 - math.exp(-dt / 0.053))

    def throw_velocity(
        self,
        sample: SideSample,
        lock: ReachLock,
        now: float,
        release_velocity: tuple[float, float, float],
        motion: tuple[float, float] = (0.0, 0.0),
        hw: float = 0.3,
        hh: float = 0.17,
        scale_factor: float = 1.0,
        missing: bool = False,
    ) -> tuple[float, float, float] | None:
        """Port of sideThrow(): side-view launch velocity for a thrown shape."""
        if (
            lock.seq != sample.seq
            or not lock.closed
            or now - lock.at < 85
        ):
            return None
        flick = (
            sample.launch
            if sample.launch and sample.launch["at"] >= lock.at and now - sample.launch["at"] < 190
            else None
        )
        z = flick["z"] if flick else sample.vz
        vx, vy, vz = release_velocity
        if missing:
            vx = vy = 0.0
            launch_y = flick["y"] if flick else 0.0
            if abs(launch_y) > 0.32:
                vy = clamp(launch_y * 1.18, -1.8, 1.8) * scale_factor
        elif math.hypot(*motion) > 0.55:
            mx, my = motion[0] * 3.0 * hw, motion[1] * 3.0 * hh
            if abs(mx) > 0.22 and mx * vx >= 0:
                vx = math.copysign(max(abs(vx), abs(mx) * 0.83), mx)
            if abs(my) > 0.22 and my * vy >= 0:
                vy = math.copysign(max(abs(vy), abs(my) * 0.83), my)
        vz = (
            clamp(z * 1.35, -2.1, 2.1) * scale_factor
            if abs(z) > 0.245 and now - sample.t < 160
            else 0.0
        )
        vector = (vx, vy, vz)
        magnitude = math.sqrt(sum(value * value for value in vector))
        cap = 2.35 * scale_factor
        if magnitude > cap:
            vector = tuple(value * cap / magnitude for value in vector)
        return vector
