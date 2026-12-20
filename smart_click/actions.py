from __future__ import annotations

from typing import Tuple

import Quartz

from .events import GestureAction


class LoggingActionSink:
    def send(self, action: GestureAction, point: Tuple[float, float]) -> None:
        print(f"[action] {action.value} @ {point[0]:.0f},{point[1]:.0f}")


class MacActionSink:
    """Posts clicks at the current Head Pointer location.

    Handy is intentionally not called yet; dictation is only logged.
    """

    def __init__(self, dry_run: bool = False):
        self.dry_run = dry_run

    def send(self, action: GestureAction, point: Tuple[float, float]) -> None:
        if action == GestureAction.DICTATION_TOGGLE:
            print("[action] dictation_toggle (Handy call deferred)")
            return

        if action not in (GestureAction.CLICK, GestureAction.DOUBLE_CLICK):
            return

        click_state = 2 if action == GestureAction.DOUBLE_CLICK else 1
        if self.dry_run:
            print(f"[dry-run] {action.value} @ {point[0]:.0f},{point[1]:.0f}")
            return
        if not self._click(point, click_state):
            print(f"[action] {action.value} failed @ {point[0]:.0f},{point[1]:.0f}")
            return
        print(f"[action] {action.value} @ {point[0]:.0f},{point[1]:.0f}")

    @staticmethod
    def _click(point: Tuple[float, float], click_state: int) -> bool:
        """Post one press and release. Returns False when the system refuses."""
        for event_type in (Quartz.kCGEventLeftMouseDown, Quartz.kCGEventLeftMouseUp):
            event = Quartz.CGEventCreateMouseEvent(
                None,
                event_type,
                point,
                Quartz.kCGMouseButtonLeft,
            )
            if event is None:
                return False
            Quartz.CGEventSetIntegerValueField(
                event, Quartz.kCGMouseEventClickState, click_state
            )
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
        return True
