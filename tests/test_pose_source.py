import unittest

from smart_click.config import Settings
from smart_click.pose_source import EyeSample, EyeTracker


class EyeTrackerTests(unittest.TestCase):
    def test_tracks_and_predicts(self):
        tracker = EyeTracker(Settings())
        for index in range(10):
            tracker.add_sample(EyeSample(0.01 * index, 0.0, 0.6, index / 30.0))
        eye = tracker.update(0.5, 1.0 / 60.0)
        self.assertGreater(eye.x, 0.0)
        self.assertTrue(tracker.locked)

    def test_face_loss_holds_last_eye(self):
        tracker = EyeTracker(Settings())
        for index in range(6):
            tracker.add_sample(EyeSample(0.02, 0.0, 0.6, index / 30.0))
        held = tracker.update(0.5, 1.0 / 60.0)
        tracker.on_face_miss(0.6)
        frozen = tracker.update(0.61, 1.0 / 60.0)
        self.assertAlmostEqual(frozen.x, held.x, places=3)
        self.assertIn(tracker.recovery.phase, ("hold", "return"))

    def test_recentered_bias(self):
        tracker = EyeTracker(Settings())
        for index in range(6):
            tracker.add_sample(EyeSample(0.05, 0.0, 0.6, index / 30.0))
        tracker.recenter()
        for index in range(10):
            eye = tracker.update(0.5 + index / 60.0, 1.0 / 60.0)
        self.assertAlmostEqual(eye.x, 0.0, places=2)


if __name__ == "__main__":
    unittest.main()
