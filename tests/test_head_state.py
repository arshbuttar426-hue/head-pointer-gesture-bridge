import unittest

from smart_click.config import Settings
from smart_click.events import FrameSignals
from smart_click.head_state import (
    CIRCULAR,
    FRONT,
    TURN_LEFT,
    TURN_RIGHT,
    UNKNOWN,
    HeadStateDetector,
)


def signal(
    nose_x: float = 0.5,
    ear_right_x: float = 0.2,
    ear_left_x: float = 0.8,
    ear_y: float = 0.3,
    t_ms: float = 1000.0,
    face_width: float = 0.2,
    ears_visible: bool = True,
) -> FrameSignals:
    return FrameSignals(
        timestamp_ms=t_ms,
        left_open=True,
        right_open=True,
        left_visible=True,
        right_visible=True,
        mouth_open=False,
        nose_x=nose_x,
        nose_y=0.5,
        nose_visible=True,
        ear_right_x=ear_right_x,
        ear_right_y=ear_y,
        ear_left_x=ear_left_x,
        ear_left_y=ear_y,
        ears_visible=ears_visible,
        face_width_norm=face_width,
    )


def feed(detector, *signals, frames: int = 2):
    """Feed each signal `frames` times: a new state has to hold to count."""
    reading = None
    for item in signals:
        for _ in range(frames):
            reading = detector.update(item)
    return reading


class HeadStateTests(unittest.TestCase):
    def test_no_ears_means_unknown(self):
        detector = HeadStateDetector(Settings())
        reading = detector.update(signal(ears_visible=False))
        self.assertEqual(reading.state, UNKNOWN)

    def test_symmetric_sides_mean_front(self):
        detector = HeadStateDetector(Settings())
        self.assertEqual(feed(detector, signal()).state, FRONT)

    def test_right_side_compress_means_right_turn(self):
        detector = HeadStateDetector(Settings())
        # Nose sits near the user's right outline end.
        reading = feed(detector, signal(nose_x=0.26, ear_right_x=0.2, ear_left_x=0.8))
        self.assertEqual(reading.state, TURN_RIGHT)
        self.assertLess(reading.right_ratio, reading.left_ratio)

    def test_left_side_compress_means_left_turn(self):
        detector = HeadStateDetector(Settings())
        reading = feed(detector, signal(nose_x=0.74, ear_right_x=0.2, ear_left_x=0.8))
        self.assertEqual(reading.state, TURN_LEFT)

    def test_vertical_motion_with_both_sides_means_circular(self):
        detector = HeadStateDetector(Settings())
        detector.update(signal(t_ms=1000.0, ear_y=0.30))
        reading = feed(
            detector,
            signal(t_ms=1033.0, ear_y=0.36),
            signal(t_ms=1066.0, ear_y=0.42),
        )
        self.assertEqual(reading.state, CIRCULAR)
        self.assertGreater(reading.vertical_speed, 0.0)

    def test_small_wobble_stays_front(self):
        detector = HeadStateDetector(Settings())
        feed(detector, signal(t_ms=1000.0, ear_y=0.30))
        reading = feed(detector, signal(t_ms=1033.0, ear_y=0.302))
        self.assertEqual(reading.state, FRONT)

    def test_turn_wins_over_vertical_motion(self):
        detector = HeadStateDetector(Settings())
        feed(detector, signal(t_ms=1000.0, nose_x=0.5, ear_y=0.30))
        reading = feed(
            detector,
            signal(t_ms=1033.0, nose_x=0.26, ear_right_x=0.2, ear_y=0.36),
        )
        self.assertEqual(reading.state, TURN_RIGHT)

    def test_learned_bias_stops_false_turns(self):
        detector = HeadStateDetector(Settings(ear_bias=0.09))
        # Real neutral data: left ratio 0.38, right ratio 0.47.
        reading = feed(detector, signal(nose_x=0.5, ear_right_x=0.406, ear_left_x=0.576))
        self.assertEqual(reading.state, FRONT)

    def test_bias_keeps_a_real_turn(self):
        detector = HeadStateDetector(Settings(ear_bias=0.09))
        reading = feed(detector, signal(nose_x=0.26, ear_right_x=0.2, ear_left_x=0.8))
        self.assertEqual(reading.state, TURN_RIGHT)

    def test_one_noisy_frame_does_not_flip_the_state(self):
        detector = HeadStateDetector(Settings())
        feed(detector, signal(), frames=3)
        self.assertEqual(detector.state, FRONT)
        # A single bad frame says turn, the next good frame says front.
        detector.update(signal(nose_x=0.26, ear_right_x=0.2, ear_left_x=0.8))
        self.assertEqual(detector.state, FRONT)

    def test_hold_can_be_one_frame(self):
        detector = HeadStateDetector(Settings(head_state_hold_frames=1))
        reading = detector.update(signal(nose_x=0.26, ear_right_x=0.2, ear_left_x=0.8))
        self.assertEqual(reading.state, TURN_RIGHT)

    def test_long_gap_clears_the_motion_speed(self):
        detector = HeadStateDetector(Settings())
        detector.update(signal(t_ms=1000.0, ear_y=0.30))
        detector.update(signal(t_ms=1033.0, ear_y=0.40))
        self.assertGreater(detector.reading.vertical_speed, 0.0)
        # One second later the head is still: the old speed must not count.
        detector.update(signal(t_ms=2000.0, ear_y=0.40))
        self.assertEqual(detector.reading.vertical_speed, 0.0)

    def test_face_loss_resets_state(self):
        detector = HeadStateDetector(Settings())
        detector.update(signal())
        blank = FrameSignals(
            timestamp_ms=2000.0,
            left_open=True,
            right_open=True,
            left_visible=False,
            right_visible=False,
            mouth_open=False,
            face_found=False,
        )
        self.assertEqual(detector.update(blank).state, UNKNOWN)


if __name__ == "__main__":
    unittest.main()
