import unittest

from smart_click.config import Settings
from smart_click.cursor_driver import (
    CursorDriver,
    display_size_px,
    eye_to_screen,
    ndc_to_screen,
)
from smart_click.parallax_math import EyePoint


class CursorDriverTests(unittest.TestCase):
    def test_center_maps_to_center(self):
        settings = Settings()
        point = eye_to_screen(EyePoint(0.0, 0.0, 0.6), settings, (1000, 800))
        self.assertAlmostEqual(point[0], 500.0)
        self.assertAlmostEqual(point[1], 400.0)

    def test_head_right_moves_pointer_right(self):
        settings = Settings()
        point = eye_to_screen(EyePoint(0.3, 0.0, 0.6), settings, (1000, 800))
        self.assertAlmostEqual(point[0], 1000.0)

    def test_invert_and_gain(self):
        settings = Settings(cursor_invert_x=True, cursor_gain_x=0.5)
        point = eye_to_screen(EyePoint(0.3, 0.0, 0.6), settings, (1000, 800))
        self.assertAlmostEqual(point[0], 250.0)

    def test_clamped_to_display(self):
        settings = Settings()
        point = eye_to_screen(EyePoint(5.0, -5.0, 0.6), settings, (1000, 800))
        self.assertAlmostEqual(point[0], 1000.0)
        self.assertAlmostEqual(point[1], 800.0)


class NdcToScreenTests(unittest.TestCase):
    def test_centre_and_edges(self):
        self.assertEqual(ndc_to_screen(0.0, 0.0, (1000, 800)), (500.0, 400.0))
        self.assertEqual(ndc_to_screen(-1.0, 1.0, (1000, 800)), (0.0, 0.0))
        self.assertEqual(ndc_to_screen(1.0, -1.0, (1000, 800)), (1000.0, 800.0))

    def test_off_screen_is_clamped(self):
        self.assertEqual(ndc_to_screen(-8.0, 8.0, (1000, 800)), (0.0, 0.0))

    def test_bad_number_is_not_clamped_into_a_corner(self):
        x, y = ndc_to_screen(float("nan"), 0.0, (1000, 800))
        self.assertNotEqual(x, 0.0)
        self.assertNotEqual(x, 1000.0)


class CursorPostTests(unittest.TestCase):
    def test_dry_run_posts_nothing(self):
        driver = CursorDriver(Settings(), size_px=(1000, 800), dry_run=True)
        point = driver.move_ndc(0.0, 0.0)
        self.assertEqual(point, (500.0, 400.0))
        self.assertEqual(driver.posted, 0)

    def test_repeated_point_is_skipped(self):
        driver = CursorDriver(Settings(), size_px=(1000, 800), dry_run=True)
        driver._post((500.2, 400.2))
        self.assertFalse(driver._post((500.4, 400.1)))
        self.assertEqual(driver.skipped, 1)
        # A new point is not skipped; a dry run still posts nothing.
        self.assertFalse(driver._post((505.0, 400.0)))
        self.assertEqual(driver.skipped, 1)
        self.assertEqual(driver.last_point, (505.0, 400.0))

    def test_bad_point_is_never_posted(self):
        driver = CursorDriver(Settings(), size_px=(1000, 800), dry_run=True)
        self.assertFalse(driver._post((float("inf"), 10.0)))
        self.assertIsNone(driver.last_point)

    def test_display_size_is_usable(self):
        width, height = display_size_px()
        self.assertGreater(width, 0)
        self.assertGreater(height, 0)
        self.assertIsInstance(width, int)


if __name__ == "__main__":
    unittest.main()
