import unittest

from smart_click.detection_priors import (
    NOSE_BOX_MAX_X,
    NOSE_BOX_MAX_Y,
    NOSE_BOX_MIN_X,
    NOSE_BOX_MIN_Y,
    nose_in_face_box,
    nose_jump_limit,
)


class DetectionPriorsTests(unittest.TestCase):
    def test_frontal_and_wide_pose_nose_accepted(self):
        for x, y in [(0.5, 0.5), (0.16, 0.40), (0.86, 0.73), (0.06, 0.16), (0.94, 0.84)]:
            self.assertTrue(nose_in_face_box(x, y))

    def test_impossible_nose_positions_rejected(self):
        for x, y in [(0.0, 0.5), (0.99, 0.5), (0.5, 0.05), (0.5, 0.95), (float("nan"), 0.5)]:
            self.assertFalse(nose_in_face_box(x, y))

    def test_bounds_match_wflw_hard_slices(self):
        # WFLW largepose p1..p99: x 0.1557..0.8586, y 0.396..0.7309.
        self.assertLessEqual(NOSE_BOX_MIN_X, 0.1557)
        self.assertGreaterEqual(NOSE_BOX_MAX_X, 0.8586)
        self.assertLessEqual(NOSE_BOX_MIN_Y, 0.396)
        self.assertGreaterEqual(NOSE_BOX_MAX_Y, 0.7309)

    def test_jump_limit_scales_with_face_size(self):
        self.assertEqual(nose_jump_limit(0.0, 0.05), 0.05)
        self.assertAlmostEqual(nose_jump_limit(0.2, 0.05), 0.4)
        self.assertAlmostEqual(nose_jump_limit(float("nan"), 0.05), 0.05)
