import math
import unittest

import numpy as np

from smart_click import hand_math


def synthetic_palm_landmarks(*, depth_m=0.45, center_u=0.5, center_v=0.5, span_m=0.08, width=640, height=480):
    """Build a simple synthetic palm: wrist + 4 MCPs in a front-facing plane.

    Source math expects image/world offsets to agree in sign:
      num += (img_u - u_mean) * W * (world_x - X_mean) + ...
      depth = f * den / num  (positive when they agree)
    And room projection: x = (.5-u)*W*depth/f*scale.
    """
    f = hand_math.FOCAL_K * height
    # World coords are arbitrary metric hand-local coords; only relative positions matter.
    # Center them around 0 for simplicity.
    cx, cy, cz = 0.0, 0.0, depth_m
    # Local layout: wrist at origin-ish, middle MCP directly above at span_m distance.
    local = {
        0: np.array([0.0, 0.0, 0.0]),                  # wrist
        5: np.array([-span_m * 0.45, -span_m * 0.75, 0.0]),  # index MCP
        9: np.array([0.0, -span_m, 0.0]),               # middle MCP (span = |0-9|)
        13: np.array([span_m * 0.35, -span_m * 0.72, 0.0]),  # ring MCP
        17: np.array([span_m * 0.65, -span_m * 0.45, 0.0]),  # pinky MCP
    }

    world = np.zeros((21, 3), dtype=float)
    image = np.zeros((21, 3), dtype=float)
    for i in range(21):
        world[i] = np.array([cx, cy, cz])
        image[i, 0] = center_u
        image[i, 1] = center_v

    for i, p in local.items():
        world[i] = np.array([cx + p[0], cy + p[1], cz + p[2]])

    # Recenter PALM points so mean matches requested center (keeps span/shape).
    palm_idx = list(hand_math.PALM)
    palm_mean = world[palm_idx].mean(axis=0)
    delta = np.array([cx, cy, cz]) - palm_mean
    for i in palm_idx:
        world[i] = world[i] + delta

    for i in palm_idx:
        image[i, 0] = center_u + (world[i, 0] - cx) * f / (world[i, 2] * width)
        image[i, 1] = center_v + (world[i, 1] - cy) * f / (world[i, 2] * height)

    # Index fingertip for projection tests (slightly farther in z), relative to index MCP.
    world[8] = world[5] + np.array([0.0, -span_m * 0.8, 0.02])
    image[8, 0] = center_u + (world[8, 0] - cx) * f / (world[8, 2] * width)
    image[8, 1] = center_v + (world[8, 1] - cy) * f / (world[8, 2] * height)
    return world, image


def make_hand_pose(*, finger_states, thumb_state="neutral"):
    """Create synthetic world landmarks for cue/extension tests.

    finger_states: [index, middle, ring, pinky] each in {"open","curled"}.
    thumb_state: "neutral" or "away".
    """
    world, _ = synthetic_palm_landmarks()
    # base local anchors copied from synthetic palm
    base_map = {5: 0, 9: 1, 13: 2, 17: 3}
    tips = {5: 8, 9: 12, 13: 16, 17: 20}
    dirs = {
        5: np.array([-0.02, -1.0, 0.0]),
        9: np.array([-0.005, -1.0, 0.0]),
        13: np.array([0.01, -1.0, 0.0]),
        17: np.array([0.03, -0.95, 0.0]),
    }
    for mcp, idx in base_map.items():
        base = world[mcp]
        direction = dirs[mcp]
        direction = direction / np.linalg.norm(direction)
        tip = tips[mcp]
        pip = mcp + 1
        dip = mcp + 2
        if finger_states[idx] == "open":
            world[pip] = base + direction * 0.03
            world[dip] = base + direction * 0.055
            world[tip] = base + direction * 0.085
        elif finger_states[idx] == "curled":
            # Curl tightly: tip close to palm/base so reach ratio is low.
            world[pip] = base + np.array([direction[0] * 0.008, 0.018, -0.01])
            world[dip] = base + np.array([direction[0] * 0.004, 0.012, -0.025])
            world[tip] = base + np.array([0.0, 0.005, -0.03])
        else:
            raise ValueError(finger_states[idx])

    # Thumb: keep near palm by default; move away for thumb_away True.
    wrist = world[0]
    index_mcp = world[5]
    middle_mcp = world[9]
    if thumb_state == "away":
        world[4] = middle_mcp + np.array([0.10, -0.02, 0.0])  # tip far from index/middle
        world[3] = middle_mcp + np.array([0.07, -0.015, 0.0])
        world[2] = middle_mcp + np.array([0.04, -0.01, 0.0])
    else:
        # tucked-ish thumb near index/palm
        world[2] = index_mcp + np.array([0.015, 0.01, 0.0])
        world[3] = index_mcp + np.array([0.02, 0.015, 0.0])
        world[4] = index_mcp + np.array([0.025, 0.02, 0.0])
    # Ensure wrist distance remains plausible
    world[0] = wrist
    return world


class ReadPalmTests(unittest.TestCase):
    def test_read_palm_sanity(self):
        world, image = synthetic_palm_landmarks(depth_m=0.45, center_u=0.42, center_v=0.55, span_m=0.09)
        r = hand_math.read_palm(world, image, frame_w=640, frame_h=480, scale=1.0, cam_offset_m=0.1)
        self.assertIsNotNone(r)
        self.assertAlmostEqual(r.u, 0.42, delta=0.02)
        self.assertAlmostEqual(r.v, 0.55, delta=0.02)
        self.assertAlmostEqual(r.depth, 0.45, delta=0.03)
        self.assertAlmostEqual(r.z, 0.45, delta=0.03)
        self.assertAlmostEqual(r.span, 0.09, delta=0.02)
        # x/y follow source projection sign convention: x=(.5-u)*W*depth/f*scale
        self.assertGreater(r.x, 0.0)  # center_u < 0.5 => +x
        self.assertLess(r.y, 0.0)     # center_v > 0.5 => negative y before/after cam offset

    def test_read_palm_rejects_out_of_frame(self):
        world, image = synthetic_palm_landmarks(center_u=1.2)
        r = hand_math.read_palm(world, image, frame_w=640, frame_h=480, scale=1.0, cam_offset_m=0.0)
        self.assertIsNone(r)

    def test_read_palm_rejects_small_span(self):
        world, image = synthetic_palm_landmarks(span_m=0.01)
        r = hand_math.read_palm(world, image, frame_w=640, frame_h=480, scale=1.0, cam_offset_m=0.0)
        self.assertIsNone(r)

    def test_read_palm_rejects_bad_depth(self):
        world, image = synthetic_palm_landmarks(depth_m=2.0)
        r = hand_math.read_palm(world, image, frame_w=640, frame_h=480, scale=1.0, cam_offset_m=0.0)
        self.assertIsNone(r)


class ExtensionAndCueTests(unittest.TestCase):
    def test_open_hand_extensions_and_cue(self):
        world = make_hand_pose(finger_states=["open", "open", "open", "open"], thumb_state="neutral")
        m = hand_math.finger_extensions(world)
        self.assertGreater(m["idx"], 0.7)
        self.assertGreater(m["rest"], 0.7)
        self.assertGreater(m["open"], 0.7)
        cue = hand_math.classify_cue(world)
        self.assertEqual(cue["cue"], "open")
        self.assertTrue(cue["spread"])

    def test_fist_extensions_and_cue(self):
        world = make_hand_pose(finger_states=["curled", "curled", "curled", "curled"], thumb_state="neutral")
        m = hand_math.finger_extensions(world)
        self.assertLess(m["idx"], 0.46)
        self.assertLess(m["open"], 0.29)
        cue = hand_math.classify_cue(world)
        self.assertEqual(cue["cue"], "fist")
        self.assertFalse(cue["thumb_away"])

    def test_point_cue(self):
        world = make_hand_pose(finger_states=["open", "curled", "curled", "curled"], thumb_state="neutral")
        cue = hand_math.classify_cue(world)
        self.assertGreater(cue["idx"], 0.64)
        self.assertLess(max(cue["ext"][1:]), 0.47)
        self.assertEqual(cue["cue"], "point")

    def test_thumb_away_rejects_fist(self):
        world = make_hand_pose(finger_states=["curled", "curled", "curled", "curled"], thumb_state="away")
        cue = hand_math.classify_cue(world)
        self.assertTrue(cue["thumb_away"])
        self.assertNotEqual(cue["cue"], "fist")  # source requires !thumbAway for fist

    def test_pose_confirmation_waits(self):
        self.assertEqual(hand_math.pose_wait_ms("point", hand_id="mouse"), 0)
        self.assertEqual(hand_math.pose_wait_ms("neutral"), 100)
        self.assertEqual(hand_math.pose_wait_ms("open", is_grab=True), 44)
        self.assertEqual(hand_math.pose_wait_ms("fist", was_fist=True), 31)
        self.assertEqual(hand_math.pose_wait_ms("fist"), 29)
        self.assertEqual(hand_math.pose_wait_ms("point"), 20)


class ProjectionAndAssignmentTests(unittest.TestCase):
    def test_world_fingertip_projection(self):
        world, image = synthetic_palm_landmarks(depth_m=0.5, center_u=0.5, center_v=0.5, span_m=0.09)
        palm = hand_math.read_palm(world, image, frame_w=640, frame_h=480, scale=1.2, cam_offset_m=0.1)
        assert palm is not None
        p = hand_math.project_world_fingertip(
            image_landmarks=image,
            world_landmarks=world,
            frame_w=640,
            frame_h=480,
            scale=1.2,
            cam_offset_m=0.1,
            depth=palm.depth,
            palm_world_z=world[0, 2],  # palm Z reference in same units as source usage
            tip_index=8,
        )
        self.assertAlmostEqual(p["tip_z"], max(0.05, palm.depth + world[8, 2] - world[0, 2]), places=6)
        self.assertAlmostEqual(p["z"], p["tip_z"] * 1.2, places=6)
        # Projected x/y should be finite and near center for centered sample.
        self.assertTrue(math.isfinite(p["x"]))
        self.assertTrue(math.isfinite(p["y"]))

    def test_assignment_cost_prefers_predicted_track(self):
        sample = {"u": 0.52, "v": 0.50, "z": 0.6, "side": "Left", "cue": "open"}
        track_near = {"id_uv": (0.5, 0.5), "du": 0.2, "dv": 0.0, "side": "Left", "raw_z": 0.6, "cue": "open"}
        track_far = {"id_uv": (0.8, 0.8), "du": 0.0, "dv": 0.0, "side": "Left", "raw_z": 0.6, "cue": "open"}
        c_near = hand_math.assignment_cost(sample, track_near, dt_s=0.1)
        c_far = hand_math.assignment_cost(sample, track_far, dt_s=0.1)
        self.assertLess(c_near, c_far)

    def test_assignment_empty_and_penalties(self):
        sample = {"u": 0.2, "v": 0.2, "z": 0.6, "side": "Left", "cue": "open"}
        self.assertEqual(hand_math.assignment_cost(sample, None, dt_s=0.0), 0.26)
        same = {"id_uv": (0.2, 0.2), "du": 0.0, "dv": 0.0, "side": "Left", "raw_z": 0.6, "cue": "open"}
        side_flip = {"id_uv": (0.2, 0.2), "du": 0.0, "dv": 0.0, "side": "Right", "raw_z": 0.6, "cue": "open"}
        depth_off = {"id_uv": (0.2, 0.2), "du": 0.0, "dv": 0.0, "side": "Left", "raw_z": 1.0, "cue": "open"}
        self.assertAlmostEqual(hand_math.assignment_cost(sample, same, dt_s=0.0), 0.0, places=6)
        self.assertAlmostEqual(hand_math.assignment_cost(sample, side_flip, dt_s=0.0), 0.029, places=6)
        self.assertAlmostEqual(hand_math.assignment_cost(sample, depth_off, dt_s=0.0), 0.04, places=6)

    def test_assignment_fast_fist_override(self):
        sample = {"u": 0.5, "v": 0.5, "z": 0.6, "side": "Left", "cue": "fist"}
        track = {
            "id_uv": (0.0, 0.0),  # would be far normally
            "du": 0.0,
            "dv": 0.0,
            "side": "Left",
            "raw_z": 0.6,
            "cue": "fist",
            "aimed": True,
            "grab": None,
        }
        cost = hand_math.assignment_cost(sample, track, dt_s=0.0, old_count=1, sample_count=1)
        self.assertLessEqual(cost, 0.24)

    def test_one_euro_param_sets_present(self):
        self.assertEqual(hand_math.ONE_EURO_PARAMS["palm_xy"]["min_cutoff"], 2.4)
        self.assertEqual(hand_math.ONE_EURO_PARAMS["palm_xy"]["beta"], 23.0)
        self.assertEqual(hand_math.ONE_EURO_PARAMS["finger_xy"]["d_cutoff"], 3.0)
        self.assertEqual(hand_math.HAND_GRACE_MS, 380)
        self.assertEqual(hand_math.HOLD_GRACE_MS, 535)


if __name__ == "__main__":
    unittest.main()
