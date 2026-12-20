import unittest

from smart_click.diagnostics import Diagnostics, RateMeter


class DiagnosticsTests(unittest.TestCase):
    def test_rate_meter_updates_after_window(self):
        meter = RateMeter(window_ms=100)
        for t in range(0, 101, 10):
            meter.tick(float(t))
        self.assertAlmostEqual(meter.value, 110.0, places=1)

    def test_diagnostics_summary(self):
        diag = Diagnostics()
        for t in range(0, 101, 10):
            diag.frame(float(t), camera_frame=True, face_found=True, inference_ms=5)
        text = diag.summary()
        self.assertIn("fps=", text)
        self.assertIn("cam=", text)
        self.assertIn("infer=", text)
        self.assertEqual(diag.frames, 11)
        self.assertEqual(diag.samples, 11)

    def test_reset(self):
        meter = RateMeter(window_ms=100)
        meter.tick(0.0)
        meter.reset()
        self.assertEqual(meter.count, 0)
        self.assertIsNone(meter.start_ms)


if __name__ == "__main__":
    unittest.main()
