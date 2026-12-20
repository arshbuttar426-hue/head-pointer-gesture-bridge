import unittest

from smart_click.face_recovery import FaceRecovery, face_area


class FaceRecoveryTests(unittest.TestCase):
    def test_face_area(self):
        area = face_area([(0.2, 0.3), (0.4, 0.7)])
        self.assertAlmostEqual(area.x, 0.3)
        self.assertAlmostEqual(area.y, 0.5)
        self.assertAlmostEqual(area.w, 0.2)
        self.assertAlmostEqual(area.h, 0.4)

    def test_first_lock_requires_three_samples(self):
        recovery = FaceRecovery(mode="face")
        for t in (0, 16, 32, 48):
            decision = recovery.submit(0.0, 0.0, 0.6, t)
        self.assertTrue(decision.accepted)
        self.assertTrue(recovery.locked)

    def test_palm_over_face_blocks_lock(self):
        recovery = FaceRecovery(mode="face")
        for t in (0, 16, 32, 48):
            recovery.submit(0.0, 0.0, 0.6, t, palm_over_face=True)
        self.assertFalse(recovery.locked)

    def test_loss_holds_then_reacquires(self):
        recovery = FaceRecovery(mode="face")
        for t in (0, 16, 32):
            recovery.submit(0.0, 0.0, 0.6, t)
        recovery.on_face_miss(100, eye=(0.0, 0.0, 0.6))
        self.assertEqual(recovery.phase, "hold")
        for t in (140, 160, 180):
            decision = recovery.submit(0.01, 0.0, 0.6, t)
        self.assertTrue(decision.accepted)
        self.assertTrue(decision.restarting)
        self.assertEqual(recovery.phase, "return")
        self.assertGreaterEqual(recovery.duration_s, 0.26)

    def test_invalid_sample_triggers_miss(self):
        recovery = FaceRecovery(mode="face")
        for t in (0, 16, 32):
            recovery.submit(0.0, 0.0, 0.6, t)
        recovery.submit(0.0, 0.0, 0.0, 100)
        self.assertEqual(recovery.phase, "hold")


if __name__ == "__main__":
    unittest.main()
