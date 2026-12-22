import unittest

from smart_click.config import Settings
from smart_click.events import FrameSignals
from smart_click.head_mouse import HeadMouse, PointerRange


def signal(nose_x: float, nose_y: float, t_ms: float = 1000.0) -> FrameSignals:
    return FrameSignals(
        timestamp_ms=t_ms,
        left_open=True,
        right_open=True,
        left_visible=True,
        right_visible=True,
        mouth_open=False,
        nose_x=nose_x,
        nose_y=nose_y,
        nose_visible=True,
    )


class PointerRangeTests(unittest.TestCase):
    def test_edges_map_to_screen_edges(self):
        pointer_range = PointerRange()
        left = pointer_range.unit_position(0.62, 0.5)
        right = pointer_range.unit_position(0.38, 0.5)
        self.assertAlmostEqual(left[0], 0.0)
        self.assertAlmostEqual(right[0], 1.0)

    def test_in_between_values_are_linear(self):
        pointer_range = PointerRange()
        middle = pointer_range.unit_position(0.50, 0.50)
        self.assertAlmostEqual(middle[0], 0.5)
        self.assertAlmostEqual(middle[1], 0.5)

    def test_out_of_range_is_clamped(self):
        pointer_range = PointerRange()
        self.assertEqual(pointer_range.unit_position(2.0, 2.0), (0.0, 1.0))
        self.assertEqual(pointer_range.unit_position(-2.0, -2.0), (1.0, 0.0))

    def test_spans(self):
        pointer_range = PointerRange()
        span_x, span_y = pointer_range.spans()
        self.assertAlmostEqual(span_x, 0.24)
        self.assertAlmostEqual(span_y, 0.24)

    def test_shift_moves_edges_and_keeps_width(self):
        pointer_range = PointerRange()
        pointer_range.shift_to(0.56, 0.40)
        self.assertAlmostEqual(pointer_range.head_left_x, 0.68)
        self.assertAlmostEqual(pointer_range.head_right_x, 0.44)
        self.assertAlmostEqual(pointer_range.head_up_y, 0.52)
        self.assertAlmostEqual(pointer_range.head_down_y, 0.28)
        span_x, span_y = pointer_range.spans()
        self.assertAlmostEqual(span_x, 0.24)
        self.assertAlmostEqual(span_y, 0.24)

    def test_edges_on_one_side_still_map_in_order(self):
        # A broken calibration: both edges sit to one side of the centre.
        pointer_range = PointerRange(
            head_left_x=0.70, head_right_x=0.60, center_x=0.50, center_y=0.5
        )
        values = [0.45, 0.50, 0.55, 0.60, 0.65, 0.72]
        mapped = [pointer_range.unit_position(value, 0.5)[0] for value in values]
        # The map keeps the calibrated direction and never jumps around.
        ordered = sorted(mapped)
        self.assertIn(mapped, (ordered, list(reversed(ordered))))
        self.assertAlmostEqual(mapped[1], 0.5)
        for value in mapped:
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)

    def test_degenerate_edges_give_the_middle(self):
        pointer_range = PointerRange(
            head_left_x=0.5, head_right_x=0.5, center_x=0.5, head_up_y=0.5,
            head_down_y=0.5, center_y=0.5,
        )
        self.assertEqual(pointer_range.unit_position(0.9, 0.9), (0.5, 0.5))

    def test_bad_numbers_give_the_middle(self):
        pointer_range = PointerRange()
        self.assertEqual(pointer_range.unit_position(float("nan"), 0.5), (0.5, 0.5))
        self.assertEqual(
            pointer_range.unit_position(0.5, float("inf")), (0.5, 0.5)
        )

    def test_shifted_centre_maps_to_middle(self):
        pointer_range = PointerRange()
        pointer_range.shift_to(0.56, 0.40)
        u, v = pointer_range.unit_position(0.56, 0.40)
        self.assertAlmostEqual(u, 0.5)
        self.assertAlmostEqual(v, 0.5)
        self.assertAlmostEqual(pointer_range.unit_position(0.68, 0.40)[0], 0.0)
        self.assertAlmostEqual(pointer_range.unit_position(0.44, 0.40)[0], 1.0)


class HeadMouseTests(unittest.TestCase):
    def test_head_left_moves_pointer_left(self):
        mouse = HeadMouse(Settings())
        ndc = mouse.update(signal(0.62, 0.5))
        self.assertIsNotNone(ndc)
        self.assertAlmostEqual(ndc[0], -1.0)

    def test_head_right_moves_pointer_right(self):
        mouse = HeadMouse(Settings())
        ndc = mouse.update(signal(0.38, 0.5))
        self.assertAlmostEqual(ndc[0], 1.0)

    def test_head_up_moves_pointer_up(self):
        mouse = HeadMouse(Settings())
        ndc = mouse.update(signal(0.5, 0.62))
        self.assertAlmostEqual(ndc[1], 1.0)

    def test_head_down_moves_pointer_down(self):
        mouse = HeadMouse(Settings())
        ndc = mouse.update(signal(0.5, 0.38))
        self.assertAlmostEqual(ndc[1], -1.0)

    def test_dropout_is_held_briefly(self):
        settings = Settings(nose_hold_ms=200)
        mouse = HeadMouse(settings)
        self.assertIsNotNone(mouse.update(signal(0.5, 0.5, 0.0)))
        # missing nose within hold window -> last position held
        missing = FrameSignals(
            timestamp_ms=100.0,
            left_open=True, right_open=True, left_visible=True, right_visible=True,
            mouth_open=False, face_found=True, nose_visible=False, nose_x=0.9, nose_y=0.9,
        )
        ndc = mouse.update(missing)
        self.assertIsNotNone(ndc)
        self.assertAlmostEqual(ndc[0], 0.0, places=2)

    def test_large_jump_is_rejected(self):
        settings = Settings(nose_hold_ms=200, max_nose_jump=0.05)
        mouse = HeadMouse(settings)
        mouse.update(signal(0.5, 0.5, 0.0))
        # impossible jump -> hold previous
        ndc = mouse.update(signal(0.9, 0.9, 40.0))
        self.assertIsNotNone(ndc)
        self.assertAlmostEqual(ndc[0], 0.0, places=1)
        self.assertAlmostEqual(ndc[1], 0.0, places=1)

    def test_bad_landmark_is_ignored(self):
        mouse = HeadMouse(Settings())
        self.assertIsNone(mouse.update(signal(float("nan"), 0.5)))
        self.assertIsNone(mouse.update(signal(0.5, float("inf"))))
        self.assertIsNone(mouse.last_ndc)

    def test_bad_timestamp_is_ignored(self):
        mouse = HeadMouse(Settings())
        self.assertIsNone(mouse.update(signal(0.5, 0.5, t_ms=float("nan"))))

    def test_no_nose_returns_none(self):
        mouse = HeadMouse(Settings())
        blank = FrameSignals(
            timestamp_ms=1000.0,
            left_open=True,
            right_open=True,
            left_visible=True,
            right_visible=True,
            mouth_open=False,
        )
        self.assertIsNone(mouse.update(blank))
        self.assertIsNone(mouse.last_ndc)

    def test_invert_and_gain(self):
        mouse = HeadMouse(Settings(cursor_invert_x=True, cursor_gain_x=0.5))
        ndc = mouse.update(signal(0.62, 0.5))
        self.assertAlmostEqual(ndc[0], 0.5)

    def test_recenter_takes_current_nose_as_middle(self):
        mouse = HeadMouse(Settings())
        mouse.update(signal(0.56, 0.40, 1000.0))
        self.assertLess(mouse.update(signal(0.56, 0.40, 1033.0))[0], 0.0)
        mouse.recenter()
        ndc = mouse.update(signal(0.56, 0.40, 1066.0))
        self.assertAlmostEqual(ndc[0], 0.0, places=6)
        self.assertAlmostEqual(ndc[1], 0.0, places=6)

    def _run(self, mouse, start_nose, step, frames=12, start_ms=1000.0):
        nose = start_nose
        result = None
        for index in range(frames):
            result = mouse.update(signal(nose, 0.5, start_ms + index * 33.0))
            nose += step
        return result

    def test_forward_guess_leads_a_moving_nose(self):
        settings = Settings(auto_center=False, cursor_predict_ms=30.0)
        plain = HeadMouse(Settings(auto_center=False, cursor_predict_ms=0.0))
        guess = HeadMouse(settings)
        raw = self._run(plain, 0.50, 0.004)
        ahead = self._run(guess, 0.50, 0.004)
        # Nose x rises toward the head-left edge, so ndc falls.
        self.assertLess(ahead[0], raw[0])
        self.assertLess(guess.advance_ndc[0], 0.0)

    def test_prediction_can_be_switched_off(self):
        mouse = HeadMouse(Settings(auto_center=False), predict=False)
        self._run(mouse, 0.50, 0.004, frames=12)
        self.assertEqual(mouse.advance_ndc, (0.0, 0.0))

    def test_no_forward_guess_when_still(self):
        mouse = HeadMouse(Settings(auto_center=False, cursor_predict_ms=30.0))
        self._run(mouse, 0.50, 0.0, frames=12)
        self.assertAlmostEqual(mouse.advance_ndc[0], 0.0, places=6)
        self.assertAlmostEqual(mouse.advance_ndc[1], 0.0, places=6)

    def test_forward_guess_is_capped(self):
        mouse = HeadMouse(
            Settings(auto_center=False, cursor_predict_ms=1000.0, cursor_predict_max_ndc=0.06)
        )
        self._run(mouse, 0.40, 0.01, frames=20)
        self.assertLessEqual(abs(mouse.advance_ndc[0]), 0.06 + 1e-9)
        self.assertLessEqual(abs(mouse.advance_ndc[1]), 0.06 + 1e-9)

    def test_pointer_stays_on_the_screen(self):
        mouse = HeadMouse(
            Settings(auto_center=False, cursor_predict_ms=1000.0, cursor_predict_max_ndc=1.0)
        )
        ndc = self._run(mouse, 0.30, 0.02, frames=25)
        self.assertGreaterEqual(ndc[0], -1.0)
        self.assertLessEqual(ndc[0], 1.0)
        self.assertGreaterEqual(ndc[1], -1.0)
        self.assertLessEqual(ndc[1], 1.0)

    def test_auto_center_after_startup_window(self):
        mouse = HeadMouse(Settings(auto_center_ms=100.0))
        ndc = None
        for index in range(20):
            ndc = mouse.update(signal(0.56, 0.40, 1000.0 + index * 33.0))
        self.assertAlmostEqual(ndc[0], 0.0, places=3)
        self.assertAlmostEqual(ndc[1], 0.0, places=3)

    def test_calibrated_center_stays_centered_after_warmup(self):
        mouse = HeadMouse(Settings())
        ndc = None
        for index in range(20):
            ndc = mouse.update(signal(0.5, 0.5, 1000.0 + index * 33.0))
        self.assertAlmostEqual(ndc[0], 0.0, places=3)
        self.assertAlmostEqual(ndc[1], 0.0, places=3)

    def test_deadzone_holds_micro_jitter(self):
        # Natural head sway: tiny movement around center should not move cursor.
        mouse = HeadMouse(Settings(auto_center=False, cursor_deadzone_ndc=0.05,
                                  cursor_one_euro_min_cutoff=10.0, cursor_one_euro_beta=0.0))
        base = mouse.update(signal(0.5, 0.5, 1000.0))
        self.assertIsNotNone(base)
        # tiny jitter (< deadzone) -> hold
        jitter = mouse.update(signal(0.502, 0.501, 1033.0))
        self.assertAlmostEqual(jitter[0], base[0], places=6)
        self.assertAlmostEqual(jitter[1], base[1], places=6)

    def test_deadzone_releases_on_intentional_move(self):
        mouse = HeadMouse(Settings(auto_center=False, cursor_deadzone_ndc=0.02,
                                  cursor_one_euro_min_cutoff=10.0, cursor_one_euro_beta=0.0))
        base = mouse.update(signal(0.5, 0.5, 1000.0))
        # intentional move well beyond deadzone (toward head-left edge => ndc decreases)
        moved = mouse.update(signal(0.56, 0.5, 1033.0))
        self.assertNotAlmostEqual(moved[0], base[0], places=3)
        # movement is continuous (no jump to full target) and in correct direction
        full = HeadMouse(Settings(auto_center=False, cursor_deadzone_ndc=0.0,
                                  cursor_one_euro_min_cutoff=10.0, cursor_one_euro_beta=0.0))
        full.update(signal(0.5, 0.5, 1000.0))
        full_moved = full.update(signal(0.56, 0.5, 1033.0))
        self.assertLess(abs(moved[0] - base[0]), abs(full_moved[0] - base[0]) + 1e-6)
        self.assertLess(moved[0], base[0])  # toward left edge in nose space -> negative ndc



if __name__ == "__main__":
    unittest.main()
