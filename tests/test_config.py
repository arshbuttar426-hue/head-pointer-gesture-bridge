import json
import math
import tempfile
import unittest
from pathlib import Path

from smart_click.config import Settings


class SettingsLoadTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name) / "calibration.json"

    def tearDown(self):
        self.folder.cleanup()

    def test_missing_file_gives_defaults(self):
        self.assertEqual(Settings.load(self.path), Settings())

    def test_broken_json_gives_defaults(self):
        self.path.write_text("{not json")
        self.assertEqual(Settings.load(self.path), Settings())

    def test_a_json_list_gives_defaults(self):
        self.path.write_text("[1, 2, 3]")
        self.assertEqual(Settings.load(self.path), Settings())

    def test_a_json_string_gives_defaults(self):
        self.path.write_text('"calibration"')
        self.assertEqual(Settings.load(self.path), Settings())

    def test_good_values_are_kept(self):
        self.path.write_text(json.dumps({"head_left_x": 0.6, "auto_center": False}))
        settings = Settings.load(self.path)
        self.assertAlmostEqual(settings.head_left_x, 0.6)
        self.assertFalse(settings.auto_center)

    def test_unknown_keys_are_ignored(self):
        self.path.write_text(json.dumps({"head_left_x": 0.6, "from_the_future": 1}))
        self.assertAlmostEqual(Settings.load(self.path).head_left_x, 0.6)

    def test_wrong_type_falls_back_to_default(self):
        self.path.write_text(
            json.dumps({"head_left_x": "wide", "auto_center": None, "camera_index": {}})
        )
        settings = Settings.load(self.path)
        self.assertAlmostEqual(settings.head_left_x, Settings().head_left_x)
        self.assertTrue(settings.auto_center)
        self.assertEqual(settings.camera_index, Settings().camera_index)

    def test_boolean_text_is_understood(self):
        self.path.write_text(json.dumps({"auto_center": "false", "use_nose_anchor": "1"}))
        settings = Settings.load(self.path)
        self.assertFalse(settings.auto_center)
        self.assertTrue(settings.use_nose_anchor)

    def test_non_finite_numbers_are_rejected(self):
        self.path.write_text('{"head_left_x": NaN, "head_up_y": Infinity}')
        settings = Settings.load(self.path)
        self.assertAlmostEqual(settings.head_left_x, Settings().head_left_x)
        self.assertAlmostEqual(settings.head_up_y, Settings().head_up_y)


class SettingsRangeTests(unittest.TestCase):
    def test_predict_time_is_not_negative(self):
        self.assertEqual(Settings(cursor_predict_ms=-50.0).cursor_predict_ms, 0.0)

    def test_predict_cap_is_within_a_screen(self):
        self.assertEqual(Settings(cursor_predict_max_ndc=9.0).cursor_predict_max_ndc, 1.0)

    def test_auto_center_time_is_not_negative(self):
        self.assertEqual(Settings(auto_center_ms=-1.0).auto_center_ms, 0.0)

    def test_ear_threshold_cannot_be_zero(self):
        self.assertGreater(Settings(ear_asymmetry=0.0).ear_asymmetry, 0.0)

    def test_gain_is_capped(self):
        self.assertEqual(Settings(cursor_gain_x=100.0).cursor_gain_x, 5.0)

    def test_nose_centre_stays_in_the_image(self):
        self.assertEqual(Settings(nose_center_x=1.4).nose_center_x, 1.0)

    def test_unknown_height_mode_falls_back(self):
        self.assertEqual(Settings(height_mode="sideways").height_mode, "auto")

    def test_hold_frames_is_at_least_one(self):
        self.assertEqual(Settings(head_state_hold_frames=0).head_state_hold_frames, 1)

    def test_nan_gain_becomes_the_low_edge(self):
        self.assertTrue(math.isfinite(Settings(cursor_gain_y=float("nan")).cursor_gain_y))


class SettingsSaveTests(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nested" / "calibration.json"
            original = Settings(head_left_x=0.61, auto_center=False, ear_bias=0.12)
            original.save(path)
            self.assertEqual(Settings.load(path), original)

    def test_save_leaves_no_temp_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calibration.json"
            Settings().save(path)
            self.assertEqual([item.name for item in path.parent.iterdir()], ["calibration.json"])

    def test_save_replaces_the_old_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calibration.json"
            path.write_text('{"head_left_x": 0.1}')
            Settings(head_left_x=0.7).save(path)
            self.assertAlmostEqual(Settings.load(path).head_left_x, 0.7)


if __name__ == "__main__":
    unittest.main()
