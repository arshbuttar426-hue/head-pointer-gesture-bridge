import unittest

from smart_click.config import Settings
from smart_click.events import FrameSignals, GestureAction
from smart_click.state_machine import GestureStateMachine


def signal(now: float, *, closed=False, visible=True, mouth=False) -> FrameSignals:
    return FrameSignals(
        timestamp_ms=now,
        left_open=not closed,
        right_open=not closed,
        left_visible=visible,
        right_visible=visible,
        mouth_open=mouth,
    )


class GestureStateMachineTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(eye_hold_frames=2, double_gap_ms=400)

    def test_single_blink_emits_click_after_timeout(self):
        machine = GestureStateMachine(self.settings)
        actions = []
        actions += machine.update(signal(0, closed=True))
        actions += machine.update(signal(20, closed=True))
        actions += machine.update(signal(40))
        self.assertEqual(actions, [])
        self.assertEqual(machine.flush(500), [GestureAction.CLICK])

    def test_double_blink_emits_double_click(self):
        machine = GestureStateMachine(self.settings)
        actions = []
        for now in (0, 20):
            actions += machine.update(signal(now, closed=True))
        actions += machine.update(signal(40))
        for now in (140, 160):
            actions += machine.update(signal(now, closed=True))
        actions += machine.update(signal(180))
        self.assertEqual(actions, [GestureAction.DOUBLE_CLICK])
        self.assertEqual(machine.flush(1000), [])

    def test_hidden_eye_suppresses_click(self):
        machine = GestureStateMachine(self.settings)
        actions = []
        actions += machine.update(signal(0, closed=True, visible=False))
        actions += machine.update(signal(20, closed=True, visible=False))
        actions += machine.update(signal(40))
        self.assertEqual(actions, [])
        self.assertEqual(machine.flush(1000), [])

    def test_mouth_rising_edge_only(self):
        machine = GestureStateMachine(self.settings)
        actions = []
        for now in (0, 30, 60):
            actions += machine.update(signal(now, mouth=True))
        for now in (90, 120):
            actions += machine.update(signal(now))
        for now in (150, 180, 210):
            actions += machine.update(signal(now, mouth=True))
        self.assertEqual(actions, [GestureAction.DICTATION_TOGGLE])


if __name__ == "__main__":
    unittest.main()
