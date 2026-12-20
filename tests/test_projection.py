import unittest

from smart_click.parallax_math import EyePoint
from smart_click.projection import mirror_frustum, off_axis_frustum, stereo_eye_points
from smart_click.viewport import compute_viewport, mac_fullscreen_viewport


class ProjectionTests(unittest.TestCase):
    def test_centered_eye_gives_symmetric_frustum(self):
        frustum = off_axis_frustum(EyePoint(0, 0, 0.6), 0.3, 0.17, near=0.006)
        self.assertAlmostEqual(frustum.left, -0.3 * 0.006 / 0.6)
        self.assertAlmostEqual(frustum.right, 0.3 * 0.006 / 0.6)
        self.assertAlmostEqual(frustum.bottom, -0.17 * 0.006 / 0.6)
        self.assertAlmostEqual(frustum.left_top, 0.17 * 0.006 / 0.6)

    def test_offset_eye_shifts_frustum(self):
        frustum = off_axis_frustum(EyePoint(0.2, 0.1, 0.6), 0.3, 0.17, near=0.006)
        self.assertLess(frustum.left, frustum.right)
        self.assertLess(frustum.bottom, frustum.left_top)

    def test_stereo_uses_ipd(self):
        left, right = stereo_eye_points(EyePoint(0, 0, 0.6), 0.063)
        self.assertAlmostEqual(left.x, -0.0315)
        self.assertAlmostEqual(right.x, 0.0315)

    def test_mirror_frustum_matches_reflected_window(self):
        eye = EyePoint(0, 0, 0.6)
        mirror = mirror_frustum(eye, 0.3, 0.17, near=0.006)
        main = off_axis_frustum(eye, 0.3, 0.17, near=0.006)
        self.assertAlmostEqual(mirror.left, main.left)
        self.assertAlmostEqual(mirror.right, main.right)

    def test_fullscreen_viewport(self):
        viewport = mac_fullscreen_viewport(600, (1200, 700))
        self.assertAlmostEqual(viewport.half_width_m, 0.3)
        self.assertAlmostEqual(viewport.half_height_m, 0.175)
        self.assertEqual(viewport.offset_x_m, 0.0)
        self.assertEqual(viewport.offset_y_m, 0.0)

    def test_window_offset(self):
        viewport = compute_viewport(600, 800, 500, 1200, 700, window_x_px=300)
        self.assertGreater(viewport.offset_x_m, 0.0)


if __name__ == "__main__":
    unittest.main()
