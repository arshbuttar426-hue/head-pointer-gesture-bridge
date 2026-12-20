import math
import unittest

from smart_click.stereo_math import (
    FOCAL,
    Observation,
    StereoRig,
    TimedObservation,
    align,
    compatible,
    describe,
    fit,
    frame_is_fresh,
    intersect,
    observe,
    rectify,
    skew,
    solve,
    steady_pair,
    validate_profile,
)


def obs_from_center(x: float, y: float, span: float, roll: float = 0.0) -> Observation:
    """Build a synthetic 4-corner observation from center/span/roll."""
    dx = math.cos(roll) * span
    dy = math.sin(roll) * span
    # describe() expects rays [33,133,362,263] and computes inter-eye vector as
    # ((r2+r3)-(r0+r1))/2 = (dx,dy). So place left eye at center-d/2, right at center+d/2.
    # Also give each eye a small local width so rays aren't degenerate; but span comes from eye centers.
    # Keep per-eye corner offset zero in x along inter-eye axis by splitting across the two points? 
    # Easier: set corners so that averages yield the desired centers.
    left_cx, left_cy = x - dx / 2.0, y - dy / 2.0
    right_cx, right_cy = x + dx / 2.0, y + dy / 2.0
    # small intra-eye corner separation (horizontal in eye-local frame) - keep tiny but nonzero not required
    e = 0.01
    rays = [
        (left_cx - e, left_cy),
        (left_cx + e, left_cy),
        (right_cx - e, right_cy),
        (right_cx + e, right_cy),
    ]
    o = describe(rays)
    assert o is not None
    return o


class ObserveDescribeTests(unittest.TestCase):
    def test_observe_uses_mediapipe_indices_and_focal(self):
        # Construct normalized points so that resulting rays are predictable.
        w, h = 640, 480
        # choose a point giving ray (0,0): x=0.5, y=0.5
        points = [None] * 400
        # Place corners symmetrically around center.
        # Want rays for indices 33,133,362,263
        coords = {
            33: (0.40, 0.50),
            133: (0.44, 0.50),
            362: (0.56, 0.50),
            263: (0.60, 0.50),
        }
        for i, (x, y) in coords.items():
            points[i] = {"x": x, "y": y}
        o = observe(points, w, h)
        self.assertIsNotNone(o)
        # manual ray check for first point
        rx = (0.40 - 0.5) * w / h / FOCAL
        ry = (0.5 - 0.50) / FOCAL
        self.assertAlmostEqual(o.rays[0][0], rx)
        self.assertAlmostEqual(o.rays[0][1], ry)
        self.assertAlmostEqual(o.y, 0.0)
        self.assertGreater(o.span, 0.016)
        self.assertLess(o.span, 0.40)

    def test_observe_rejects_out_of_bounds_or_missing(self):
        w, h = 640, 480
        points = {33: {"x": 0.4, "y": 0.5}, 133: {"x": 0.44, "y": 0.5}, 362: {"x": 0.56, "y": 0.5}, 263: {"x": 0.6, "y": 0.5}}
        self.assertIsNotNone(observe(points, w, h))
        bad = dict(points)
        bad[33] = {"x": 0.001, "y": 0.5}
        self.assertIsNone(observe(bad, w, h))
        missing = dict(points)
        del missing[263]
        self.assertIsNone(observe(missing, w, h))
        self.assertIsNone(observe(points, 0, h))

    def test_describe_rejects_bad_span(self):
        # Too small span
        tiny = [(0.0, 0.0), (0.001, 0.0), (0.002, 0.0), (0.003, 0.0)]
        self.assertIsNone(describe(tiny))
        # Too large
        huge = [(-0.5, 0.0), (-0.3, 0.0), (0.3, 0.0), (0.5, 0.0)]
        self.assertIsNone(describe(huge))


class RectifyIntersectSolveTests(unittest.TestCase):
    def test_rectify_identity_at_zero_angle_unit_zoom(self):
        o = obs_from_center(0.05, -0.02, 0.12, roll=0.03)
        r = rectify(o, 0.0, 1.0)
        self.assertIsNotNone(r)
        self.assertAlmostEqual(r.x, o.x)
        self.assertAlmostEqual(r.y, o.y)
        self.assertAlmostEqual(r.span, o.span)
        self.assertAlmostEqual(r.roll, o.roll)

    def test_intersect_synthetic_symmetric_rig(self):
        # Rig: baseline 0.25m, no toe-in, no zoom/focus, order=1.
        # For a point at depth z, disparity = baseline/z and x_obs = -X/z (from projection)
        # Use solve/intersect conventions from source:
        # disparity = order*(a.x - b.x) = baseline/z => a.x-b.x = baseline/z
        # x = -(a.x+b.x)*z/2, y=(a.y+b.y)*z/2, width=(a.span+b.span)*z/2
        z = 0.6
        baseline = 0.25
        width = 0.063  # meters, inter-eye
        X, Y = 0.02, -0.01
        # Choose a.x,b.x so that -(a.x+b.x)*z/2 = X and a.x-b.x = baseline/z
        disparity = baseline / z
        s = -2 * X / z  # a.x+b.x
        ax = (s + disparity) / 2.0
        bx = (s - disparity) / 2.0
        ay = by = Y / z
        span = width / z
        a = obs_from_center(ax, ay, span)
        b = obs_from_center(bx, by, span)
        rig = StereoRig(baseline=baseline, zoom=1.0, order=1, focus=1.0, angle=0.0)
        hit = intersect((a, b), rig)
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit.z, z, places=6)
        self.assertAlmostEqual(hit.x, X, places=6)
        self.assertAlmostEqual(hit.y, Y, places=6)
        self.assertAlmostEqual(hit.width, width, places=6)
        self.assertAlmostEqual(hit.residual, 0.0, places=6)
        self.assertAlmostEqual(hit.disparity, disparity, places=6)

    def test_intersect_rejects_roll_mismatch_and_bad_disparity(self):
        z = 0.6
        baseline = 0.25
        disparity = baseline / z
        a = obs_from_center(disparity / 2, 0.0, 0.1, roll=0.0)
        b = obs_from_center(-disparity / 2, 0.0, 0.1, roll=0.4)
        rig = StereoRig(baseline=baseline, zoom=1.0, order=1, focus=1.0)
        self.assertIsNone(intersect((a, b), rig))
        # negative/tiny disparity
        a2 = obs_from_center(0.0, 0.0, 0.1)
        b2 = obs_from_center(0.0, 0.0, 0.1)
        self.assertIsNone(intersect((a2, b2), rig))

    def test_solve_round_trip_zero_pose(self):
        # With zero pitch/yaw and x0/y0/z0 at the point, solve should return origin-ish.
        z = 0.6
        baseline = 0.25
        width = 0.063
        X, Y = 0.01, -0.02
        disparity = baseline / z
        s = -2 * X / z
        ax = (s + disparity) / 2.0
        bx = (s - disparity) / 2.0
        ay = by = Y / z
        span = width / z
        a = obs_from_center(ax, ay, span)
        b = obs_from_center(bx, by, span)
        rig = StereoRig(
            baseline=baseline, zoom=1.0, order=1, focus=1.0, angle=0.0,
            pitch=0.0, yaw=0.0, width=width, residual=0.0, x0=X, y0=Y, z0=z,
        )
        p = solve((a, b), rig)
        self.assertIsNotNone(p)
        self.assertAlmostEqual(p.x, 0.0, places=6)
        self.assertAlmostEqual(p.y, 0.0, places=6)
        self.assertAlmostEqual(p.z, z, places=6)

    def test_solve_rejects_mismatched_width_or_residual(self):
        z = 0.6
        baseline = 0.25
        width = 0.063
        disparity = baseline / z
        ax, bx = disparity / 2, -disparity / 2
        a = obs_from_center(ax, 0.0, width / z)
        b = obs_from_center(bx, 0.0, width / z)
        rig = StereoRig(baseline=baseline, zoom=1.0, order=1, focus=1.0, width=width * 2.0, residual=0.0, x0=0.0, y0=0.0, z0=z)
        self.assertIsNone(solve((a, b), rig))


class FitTests(unittest.TestCase):
    def _make_pair_for_point(self, X: float, Y: float, Z: float, rig: StereoRig) -> tuple[Observation, Observation]:
        """Inverse of intersect/rectify for a synthetic point using a known rig.

        Constructs observations that intersect() will map back to (X,Y,Z) under rig.
        """
        # Forward model: for each camera, we produce rectified rays with desired a.x,a.y,span then
        # invert rectify by applying inverse rotation/zoom. Easier: build rectified observations then
        # un-rectify by applying rectify with negative angle and inverse zoom formula.
        order = rig.order
        zoom = rig.zoom
        focus = rig.focus
        baseline = rig.baseline
        # Desired rectified coords
        # x = -(a.x+b.x)*Z/2 => a.x+b.x = -2*X/Z
        # disparity = order*(a.x-b.x)=baseline/Z => a.x-b.x = order*baseline/Z
        s = -2 * X / Z
        d = order * baseline / Z
        ax_r = (s + d) / 2.0
        bx_r = (s - d) / 2.0
        ay_r = Y / Z
        by_r = Y / Z
        span_r = rig.width / Z
        a_rect = obs_from_center(ax_r, ay_r, span_r)
        b_rect = obs_from_center(bx_r, by_r, span_r)

        # Invert rectify(obs, angle, zf): forward = -s*x + c*zf; Xr=(x*c+s*zf)/forward; Yr=y/forward
        # Inverse: given (Xr,Yr), solve for (x,y). From Yr = y/forward => y = Yr*forward.
        # And Xr = (x*c + s*zf)/forward. Also forward = -s*x + c*zf.
        # Solve linear system:
        # Xr*(-s*x + c*zf) = x*c + s*zf => -Xr*s*x + Xr*c*zf = x*c + s*zf
        # => -Xr*s*x - x*c = s*zf - Xr*c*zf => -x*(Xr*s + c) = zf*s(1 - Xr*c/s?) better solve directly:
        # From equations: x*c + s*zf = Xr*forward; -s*x + c*zf = forward
        # => x*c + s*zf = Xr*(-s*x + c*zf)
        # => x*c + Xr*s*x = Xr*c*zf - s*zf => x*(c + Xr*s) = zf*(Xr*c - s)
        # => x = zf*(Xr*c - s)/(c + Xr*s)
        # forward = -s*x + c*zf
        # y = Yr*forward
        def unrectify(obs: Observation, angle_deg: float, zf: float) -> Observation:
            ang = math.radians(angle_deg)
            c = math.cos(ang)
            s = math.sin(ang)
            rays = []
            for Xr, Yr in obs.rays:
                denom = (c + Xr * s)
                if abs(denom) < 1e-9:
                    raise ValueError("cannot invert")
                x = zf * (Xr * c - s) / denom
                forward = -s * x + c * zf
                y = Yr * forward
                rays.append((x, y))
            o = describe(rays)
            assert o is not None
            return o

        a = unrectify(a_rect, order * rig.angle, focus / math.sqrt(zoom))
        b = unrectify(b_rect, -order * rig.angle, focus * math.sqrt(zoom))
        return a, b

    def test_fit_recovers_synthetic_rig_without_range(self):
        true_rig = StereoRig(
            baseline=0.14, zoom=1.0, order=1, focus=1.0, angle=1.5,
            pitch=0.0, yaw=0.0, width=0.063, residual=0.0, x0=0.0, y0=0.0, z0=0.6,
        )
        # Use a point straight ahead; choose near/far z so span ratio and separation constraints hold.
        near = self._make_pair_for_point(0.0, 0.0, 0.60, true_rig)
        far = self._make_pair_for_point(0.0, 0.0, 0.90, true_rig)
        got = fit(near, far, baseline_m=0.14, range_mm=None)
        self.assertIsNotNone(got)
        assert got is not None
        self.assertEqual(got.order, 1)
        self.assertAlmostEqual(got.baseline, 0.14)
        self.assertAlmostEqual(got.zoom, 1.0, places=3)
        self.assertAlmostEqual(got.angle, 1.5, places=1)
        self.assertAlmostEqual(got.width, 0.063, places=3)
        # solved point should be near the original
        p = solve(near, got)
        self.assertIsNotNone(p)
        assert p is not None
        self.assertAlmostEqual(p.z, 0.6, places=2)
        self.assertAlmostEqual(p.x, 0.0, places=2)
        self.assertAlmostEqual(p.y, 0.0, places=2)

    def test_fit_rejects_bad_inputs(self):
        true_rig = StereoRig(baseline=0.14, zoom=1.0, order=1, focus=1.0, angle=1.5, width=0.063)
        near = self._make_pair_for_point(0.0, 0.0, 0.60, true_rig)
        far = self._make_pair_for_point(0.0, 0.0, 0.90, true_rig)
        self.assertIsNone(fit(near, far, baseline_m=0.02))  # baseline too small
        self.assertIsNone(fit(None, far, baseline_m=0.14))
        # same distance (no z separation)
        same = self._make_pair_for_point(0.0, 0.0, 0.60, true_rig)
        self.assertIsNone(fit(near, same, baseline_m=0.14))


class TimingAlignTests(unittest.TestCase):
    def test_skew_prefers_capture_time(self):
        a = TimedObservation(view=obs_from_center(0, 0, 0.1), time=100.0, present=1000.0)
        b = TimedObservation(view=obs_from_center(0, 0, 0.1), time=90.0, present=900.0)
        self.assertAlmostEqual(skew(a, b), 10.0)

    def test_compatible_direct_and_interpolated(self):
        a = TimedObservation(view=obs_from_center(0, 0, 0.1), time=100.0)
        b = TimedObservation(view=obs_from_center(0, 0, 0.1), time=80.0)
        self.assertTrue(compatible(a, b))  # 20ms
        b2 = TimedObservation(view=obs_from_center(0, 0, 0.1), time=50.0)
        self.assertFalse(compatible(a, b2))  # 50ms but no previous
        # previous sample for the newer side (a, index 0) at t=40 gives span 60ms >=50 and <=134
        prev = [TimedObservation(view=obs_from_center(0, 0, 0.1), time=40.0), None]
        self.assertTrue(compatible(a, b2, prev))
        # too large skew
        b3 = TimedObservation(view=obs_from_center(0, 0, 0.1), time=40.0)
        self.assertFalse(compatible(a, b3, prev))  # 60ms > 54
        # old frame drop guard
        self.assertFalse(frame_is_fresh(100.0, 260.0))
        self.assertTrue(frame_is_fresh(100.0, 240.0))

    def test_align_interpolates_newer_frame(self):
        # newer is a (dt>0), previous for a exists.
        view_new = obs_from_center(0.0, 0.0, 0.1)
        view_old = obs_from_center(0.1, 0.0, 0.1)
        a = TimedObservation(view=view_new, time=100.0)
        b = TimedObservation(view=obs_from_center(0.2, 0.0, 0.1), time=80.0)
        prev_a = TimedObservation(view=view_old, time=60.0)
        aligned_a, aligned_b = align((a, b), previous=[prev_a, None])
        self.assertIsNotNone(aligned_a)
        # dt=20, span=40, k=0.5, so interpolated toward prev_a by 0.5: 0 + 0.5*(0.1-0)=0.05
        self.assertAlmostEqual(aligned_a.x, 0.05, places=6)
        self.assertAlmostEqual(aligned_b.x, 0.2, places=6)

    def test_steady_pair_median_and_window(self):
        # 7 samples over >=490ms, stable
        samples = []
        for i in range(7):
            a = obs_from_center(0.01 + (0.001 if i == 3 else 0.0), 0.0, 0.1)
            b = obs_from_center(-0.01, 0.0, 0.1)
            samples.append(((a, b), i * 100.0))  # 0..600ms
        pair = steady_pair(samples)
        self.assertIsNotNone(pair)
        assert pair is not None
        self.assertAlmostEqual(pair[0].x, 0.01, places=3)
        # unstable should fail
        bad = []
        for i in range(7):
            a = obs_from_center(0.01 + i * 0.01, 0.0, 0.1)
            b = obs_from_center(-0.01, 0.0, 0.1)
            bad.append(((a, b), i * 100.0))
        self.assertIsNone(steady_pair(bad))


class ProfileValidationTests(unittest.TestCase):
    def test_validate_profile(self):
        good = {
            "angle": 1.5, "order": 1, "baseline": 0.142, "focus": 1.0, "zoom": 1.02,
            "width": 0.063, "residual": 0.01, "pitch": 0.0, "yaw": 0.0,
            "x0": 0.0, "y0": 0.0, "z0": 0.6, "range": 600,
        }
        self.assertTrue(validate_profile(good))
        bad = dict(good)
        bad["order"] = 2
        self.assertFalse(validate_profile(bad))
        bad2 = dict(good)
        bad2["baseline"] = 0.5
        self.assertFalse(validate_profile(bad2))
        bad3 = dict(good)
        bad3["zoom"] = 0
        self.assertFalse(validate_profile(bad3))
        bad4 = dict(good)
        del bad4["x0"]
        self.assertFalse(validate_profile(bad4))

    def test_rig_as_dict_round_trip(self):
        rig = StereoRig(baseline=0.14, zoom=1.0, order=1, focus=1.0, angle=1.5, width=0.063, x0=0.0, y0=0.0, z0=0.6)
        d = rig.as_dict()
        self.assertEqual(d["baseline"], 0.14)
        self.assertTrue(validate_profile(d))
        rig2 = StereoRig.from_dict(d)
        self.assertEqual(rig2, rig)


if __name__ == "__main__":
    unittest.main()
