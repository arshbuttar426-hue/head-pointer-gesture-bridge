import unittest

from smart_click.interaction import (
    aim_ray,
    carry_goal,
    cue_from_extensions,
    finger_openness,
    pose_wait_ms,
    push_sweep,
    release_throw,
    target_score,
)


class InteractionTests(unittest.TestCase):
    def test_guided_aim(self):
        aim = aim_ray((0, 0, 0.6), (0, 0, 0.4), 0.3, 0.17, u=0.0, v=0.0)
        self.assertTrue(aim.valid)
        self.assertAlmostEqual(aim.target[0], 0.0)

    def test_sightline_rejects_hand_too_close(self):
        aim = aim_ray((0, 0, 0.6), (0, 0, 0.01), 0.3, 0.17, guided=False)
        self.assertFalse(aim.valid)

    def test_target_score_has_angular_gate(self):
        eye = (0.0, 0.0, 0.6)
        direction = (0.0, 0.0, -1.0)
        self.assertIsNotNone(target_score(eye, (0.02, 0.0, -0.2), direction, 0.05))
        self.assertIsNone(target_score(eye, (0.3, 0.0, -0.2), direction, 0.05))

    def test_carry_preserves_depth_and_clamps(self):
        goal = carry_goal(
            (0.0, 0.0, 0.6),
            (2.0, -2.0, 0.7),
            (0.0, 0.0, 0.0),
            -0.2,
            0.6,
            0.3,
            0.17,
            0.05,
        )
        self.assertLessEqual(goal[0], 0.25)
        self.assertGreaterEqual(round(goal[1], 9), -0.12)
        self.assertLessEqual(goal[2], 0.06)

    def test_push_sweep_pointing_has_no_lateral(self):
        force = push_sweep(
            (0.0, 0.0, -0.6),
            (0.0, 0.0, -1.0),
            (0.4, 0.0, 0.0),
            0.0,
            pointing=True,
        )
        self.assertEqual(force.acceleration[0], 0.0)

    def test_release_throw_needs_velocity(self):
        self.assertIsNone(release_throw((0.0, 0.0, 0.0), 100, 150))
        thrown = release_throw((0.0, 0.0, 0.5), 100, 150)
        self.assertIsNotNone(thrown)
        self.assertAlmostEqual(thrown[2], 0.44)

    def test_cue_and_waits(self):
        self.assertAlmostEqual(finger_openness([1.0, 0.0, 0.0, 0.0]), 0.25)
        self.assertEqual(cue_from_extensions([0.8, 0.2, 0.2, 0.2]), "point")
        self.assertEqual(cue_from_extensions([0.2, 0.2, 0.2, 0.2]), "fist")
        self.assertEqual(pose_wait_ms("neutral", mouse=True), 0.0)
        self.assertEqual(pose_wait_ms("fist"), 31.0)
        self.assertEqual(pose_wait_ms("unknown_pose"), 20.0)

    def test_spread_is_reachable(self):
        # A wide hand is also three open fingers, so the wider pose must win.
        self.assertEqual(cue_from_extensions([0.9, 0.9, 0.9, 0.9]), "spread")
        self.assertEqual(cue_from_extensions([0.6, 0.6, 0.6, 0.2]), "open")

    def test_short_extension_list_is_neutral(self):
        self.assertEqual(cue_from_extensions([0.9, 0.9]), "neutral")
        self.assertAlmostEqual(finger_openness([]), 0.0)


if __name__ == "__main__":
    unittest.main()
