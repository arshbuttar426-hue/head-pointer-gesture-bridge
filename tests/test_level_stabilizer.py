import unittest

from smart_click.level_stabilizer import LevelStabilizer


class LevelStabilizerTests(unittest.TestCase):
    def test_free_mode_returns_raw_y(self):
        level = LevelStabilizer(height_mode="free")
        self.assertEqual(level.level_y(0.2, 0.6, 0, locked=True), 0.2)
        self.assertEqual(level.depth_bias(0.6), 0.0)

    def test_fixed_mode_holds_center(self):
        level = LevelStabilizer(height_mode="fixed")
        self.assertEqual(level.level_y(0.2, 0.6, 0, locked=True), 0.2)
        self.assertEqual(level.level_y(0.9, 0.7, 50, locked=True), 0.2)

    def test_depth_motion_keeps_horizon(self):
        level = LevelStabilizer()
        level.level_y(0.1, 0.6, 0, locked=True)
        level.level_y(0.11, 0.5, 40, locked=True)
        level.level_y(0.12, 0.4, 80, locked=True)
        self.assertLessEqual(abs(level.state.slope), 0.72)
        self.assertLess(abs(level.depth_bias(0.5)), 0.5)

    def test_reset_clears_state(self):
        level = LevelStabilizer()
        level.level_y(0.1, 0.6, 0, locked=True)
        level.reset()
        self.assertIsNone(level.state)
        self.assertEqual(level.depth_bias(0.6), 0.0)


if __name__ == "__main__":
    unittest.main()
