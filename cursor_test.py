from __future__ import annotations

import argparse
import math
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import AppKit
import Foundation
import Quartz
import objc
from AppKit import (
    NSBackingStoreBuffered,
    NSBezierPath,
    NSBorderlessWindowMask,
    NSColor,
    NSEvent,
    NSFloatingWindowLevel,
    NSFont,
    NSFontAttributeName,
    NSForegroundColorAttributeName,
    NSKeyDownMask,
    NSRectFill,
    NSView,
    NSWindow,
)
from Foundation import NSMakePoint, NSMakeRect, NSString

from smart_click.actions import MacActionSink
from smart_click.config import Settings
from smart_click.cursor_driver import CursorDriver
from smart_click.diagnostics import Diagnostics
from smart_click.events import FrameSignals, GestureAction
from smart_click.eye_adapter import eye_sample_from_signal
from smart_click.head_mouse import HeadMouse
from smart_click.head_state import HeadStateDetector
from smart_click.parallax_math import EyePoint
from smart_click.point_source import HeadPointerPoint
from smart_click.pose_source import EyeTracker
from smart_click.projection import world_to_screen_ndc
from smart_click.state_machine import GestureStateMachine
from smart_click.viewport import mac_fullscreen_viewport

DEFAULT_CALIBRATION = Path(__file__).with_name("calibration.json")


@dataclass(frozen=True)
class WorldTarget:
    name: str
    point: Tuple[float, float, float]
    radius_m: float


WORLD_TARGETS = (
    WorldTarget("near", (0.12, 0.06, -0.12), 0.035),
    WorldTarget("left", (-0.20, -0.04, -0.28), 0.045),
    WorldTarget("right", (0.22, 0.02, -0.38), 0.055),
    WorldTarget("deep", (0.0, -0.10, -0.55), 0.070),
)


@dataclass
class TestState:
    # Not a pytest test class: the name only means "state for the test tool".
    __test__ = False

    settings: Settings
    args: argparse.Namespace
    point_source: HeadPointerPoint
    sink: MacActionSink
    machine: GestureStateMachine
    tracker: EyeTracker
    diagnostics: Diagnostics
    head_state: HeadStateDetector
    source: object | None = None
    driver: CursorDriver | None = None
    head_mouse: HeadMouse | None = None
    drive_cursor: bool = False
    pointer: Tuple[float, float] = (0.0, 0.0)
    eye: EyePoint = field(default_factory=EyePoint.default)
    signal: FrameSignals | None = None
    log: List[str] = field(default_factory=list)
    scores: dict[str, int] = field(default_factory=dict)
    started: float = field(default_factory=time.monotonic)
    flash_until: float = 0.0
    show_pose: bool = True
    synthetic_closed: bool = False
    synthetic_mouth: bool = False

    def display_size_px(self) -> Tuple[int, int]:
        display = Quartz.CGMainDisplayID()
        return (
            int(Quartz.CGDisplayPixelsWide(display)),
            int(Quartz.CGDisplayPixelsHigh(display)),
        )

    def synthetic_signal(self) -> FrameSignals:
        return FrameSignals(
            timestamp_ms=time.monotonic() * 1000.0,
            left_open=not self.synthetic_closed,
            right_open=not self.synthetic_closed,
            left_visible=True,
            right_visible=True,
            mouth_open=self.synthetic_mouth,
            face_found=True,
        )

    def send(self, actions: List[GestureAction]) -> None:
        now_ms = time.monotonic() * 1000.0
        actions.extend(self.machine.flush(now_ms))
        for action in actions:
            self.sink.send(action, self.pointer)
            name = action.value
            if action in (GestureAction.CLICK, GestureAction.DOUBLE_CLICK):
                for target in WORLD_TARGETS:
                    px, py = self.target_pixel(target)
                    if math.hypot(self.pointer[0] - px, self.pointer[1] - py) < 28:
                        self.scores[target.name] = self.scores.get(target.name, 0) + 1
                        name += f" -> {target.name}"
                self.flash_until = time.monotonic() + 0.18
            self.log.append(name)
            del self.log[:-6]

    def target_pixel(self, target: WorldTarget) -> Tuple[float, float]:
        width, height = self.display_size_px()
        viewport = mac_fullscreen_viewport(
            self.settings.screen_width_mm,
            (width, height),
            self.settings.near_m,
            self.settings.far_m,
        )
        ndc_x, ndc_y = world_to_screen_ndc(
            self.eye,
            target.point,
            viewport.half_width_m,
            viewport.half_height_m,
        )
        return (ndc_x + 1.0) / 2.0 * width, (1.0 - ndc_y) / 2.0 * height

    def tick(self) -> None:
        now = time.monotonic()
        dt = max(1e-3, now - getattr(self, "_last_tick", now - 1.0 / 30.0))
        self._last_tick = now

        if self.source is not None:
            signal = self.source.read()
            self.signal = signal
            self.diagnostics.frame(
                now * 1000.0,
                camera_frame=True,
                face_found=signal.face_found,
            )
            sample = eye_sample_from_signal(signal, self.settings)
            if sample is None:
                self.tracker.on_face_miss(now)
            else:
                self.tracker.add_sample(sample, points=signal.face_points)
            self.eye = self.tracker.update(now, dt)
            self.head_state.update(signal)
            ndc = self.head_mouse.update(signal) if self.head_mouse else None
            if self.drive_cursor and self.driver is not None and ndc is not None:
                self.pointer = self.driver.move_ndc(ndc[0], ndc[1])
            else:
                self.pointer = self.point_source.read()
            self.send(self.machine.update(signal))
        else:
            signal = self.synthetic_signal()
            self.signal = signal
            self.diagnostics.frame(now * 1000.0, face_found=False)
            self.eye = self.tracker.update(now, dt)
            self.pointer = self.point_source.read()
            self.send(self.machine.update(signal))
            self.synthetic_closed = False
            self.synthetic_mouth = False

        if self.args.auto_quit and now - self.started >= self.args.auto_quit:
            AppKit.NSApp.terminate_(None)

    def blink(self) -> None:
        for closed in (True, True, False):
            self.synthetic_closed = closed
            signal = self.synthetic_signal()
            self.send(self.machine.update(signal))
            time.sleep(0.03)
        self.synthetic_closed = False

    def double_blink(self) -> None:
        for _ in range(2):
            self.blink()
            time.sleep(0.12)

    def mouth(self) -> None:
        for open_mouth in (True, True, True, False, False):
            self.synthetic_mouth = open_mouth
            self.send(self.machine.update(self.synthetic_signal()))
            time.sleep(0.03)
        self.synthetic_mouth = False


def _quartz_to_view(state: TestState, x: float, y: float) -> Tuple[float, float]:
    frame = AppKit.NSScreen.mainScreen().frame()
    width, height = state.display_size_px()
    scale_x = frame.size.width / max(width, 1)
    scale_y = frame.size.height / max(height, 1)
    return (
        frame.origin.x + x * scale_x,
        frame.origin.y + frame.size.height - y * scale_y,
    )


def _circle(center, radius: float, color, line_width: float = 1.5) -> None:
    path = NSBezierPath.bezierPathWithOvalInRect_(
        NSMakeRect(center[0] - radius, center[1] - radius, radius * 2, radius * 2)
    )
    path.setLineWidth_(line_width)
    color.setStroke()
    path.stroke()


def _text(x: float, y: float, string: str, color, size: float = 12.0) -> None:
    font = NSFont.fontWithName_size_("Menlo", size) or AppKit.NSFont.systemFontOfSize_(size)
    attributes = {
        NSFontAttributeName: font,
        NSForegroundColorAttributeName: color,
    }
    NSString.stringWithString_(string).drawAtPoint_withAttributes_(
        NSMakePoint(x, y), attributes
    )


class CursorTestView(NSView):
    def initWithFrame_andState_(self, frame, state: TestState):
        self = objc.super(CursorTestView, self).initWithFrame_(frame)
        if self is not None:
            self.testState = state
        return self

    def drawRect_(self, rect) -> None:
        try:
            self._draw_overlay(rect)
        except Exception:
            traceback.print_exc(file=sys.stderr)

    def _draw_overlay(self, rect) -> None:
            NSColor.clearColor().setFill()
            NSRectFill(rect)
            state = self.testState
            height = self.frame().size.height

            cyan = NSColor.colorWithCalibratedRed_green_blue_alpha_(0.15, 0.9, 1.0, 0.95)
            green = NSColor.colorWithCalibratedRed_green_blue_alpha_(0.2, 1.0, 0.45, 0.9)
            purple = NSColor.colorWithCalibratedRed_green_blue_alpha_(0.75, 0.45, 1.0, 0.9)
            dim = NSColor.colorWithCalibratedRed_green_blue_alpha_(0.6, 0.7, 0.8, 0.65)
            white = NSColor.whiteColor()

            if state.show_pose:
                for target in WORLD_TARGETS:
                    px, py = state.target_pixel(target)
                    vx, vy = _quartz_to_view(state, px, py)
                    depth_scale = 0.6 / max(0.1, state.eye.z - target.point[2])
                    radius = 10.0 + target.radius_m * 180.0 * depth_scale
                    _circle((vx, vy), radius, purple, 1.0)
                    _text(vx + radius + 4, vy - 6, target.name, dim, 10.0)
                    score = state.scores.get(target.name, 0)
                    if score:
                        _text(vx + radius + 4, vy - 18, f"hits={score}", green, 10.0)

                eye_px = (state.eye.x / (state.settings.screen_width_mm / 2000.0) + 1.0) / 2.0 * state.display_size_px()[0]
                eye_py = (1.0 - state.eye.y / (state.settings.screen_height_mm / 2000.0)) / 2.0 * state.display_size_px()[1]
                ex, ey = _quartz_to_view(state, eye_px, eye_py)
                _circle((ex, ey), 8, green, 1.5)
                _text(ex + 12, ey + 4, "eye", green, 10.0)

            px, py = _quartz_to_view(state, *state.pointer)
            flash = time.monotonic() < state.flash_until
            _circle((px, py), 18 if not flash else 28, cyan if not flash else white, 2.0)
            _circle((px, py), 3, cyan, 2.0)

            lines = [
                "HEAD POINTER TEST (native cursor kept)",
                f"mode      = {'camera' if state.source is not None else 'synthetic'}  {'DRY-RUN' if state.args.dry_run else 'LIVE CLICKS'}  {'BRIDGE CURSOR' if state.drive_cursor else 'NATIVE CURSOR'}",
                f"pointer   = {state.pointer[0]:.0f},{state.pointer[1]:.0f}",
                f"eye       = {state.eye.x:.3f},{state.eye.y:.3f},{state.eye.z:.3f} m",
                f"gesture   = {state.log[-1] if state.log else '-'}",
                f"diagnostics = {state.diagnostics.summary()}",
                f"head      = {state.head_state.state}  "
                f"sides=({state.head_state.reading.left_ratio:.2f},"
                f"{state.head_state.reading.right_ratio:.2f})",
                "keys: b blink | d double | m mouth | r recenter | p pose | q quit",
            ]
            y = height - 24.0
            for line in lines:
                _text(18.0, y, line, white if line.startswith("HEAD") else dim, 12.0)
                y -= 17.0


class TimerTarget(AppKit.NSObject):
    def initWithState_(self, state: TestState):
        self = objc.super(TimerTarget, self).init()
        if self is not None:
            self.testState = state
        return self

    def tick_(self, timer) -> None:
        try:
            self.testState.tick()
        except Exception:
            traceback.print_exc(file=sys.stderr)

    def autoQuit_(self, timer) -> None:
        AppKit.NSApp.terminate_(None)


def handle_key(event, state: TestState):
    characters = event.charactersIgnoringModifiers() or ""
    key = characters.lower()
    if key == "b":
        state.blink()
    elif key == "d":
        state.double_blink()
    elif key == "m":
        state.mouth()
    elif key == "r":
        state.tracker.recenter()
        if state.head_mouse is not None:
            state.head_mouse.recenter()
    elif key == "p":
        state.show_pose = not state.show_pose
    elif key == "q":
        AppKit.NSApp.terminate_(None)
    return event


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="On-screen cursor/gesture test for the native Head Pointer bridge."
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-camera", action="store_true")
    parser.add_argument(
        "--drive-cursor",
        action="store_true",
        help="Move the pointer from the tracked nose instead of the native Head Pointer.",
    )
    parser.add_argument("--camera-index", type=int, default=None)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--auto-quit", type=float, default=0.0)
    parser.add_argument("--invert-x", action="store_true")
    parser.add_argument("--invert-y", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = Settings.load(args.calibration)
    if args.camera_index is not None:
        settings.camera_index = args.camera_index
    if args.invert_x:
        settings.cursor_invert_x = True
    if args.invert_y:
        settings.cursor_invert_y = True

    source = None
    if not args.no_camera:
        from smart_click.vision_source import VisionFrameSource

        source = VisionFrameSource(settings, args.camera_index)

    state = TestState(
        settings=settings,
        args=args,
        point_source=HeadPointerPoint(),
        sink=MacActionSink(dry_run=args.dry_run),
        machine=GestureStateMachine(settings),
        tracker=EyeTracker(settings),
        diagnostics=Diagnostics(),
        head_state=HeadStateDetector(settings),
        source=source,
        drive_cursor=args.drive_cursor,
    )
    if args.drive_cursor:
        state.driver = CursorDriver(settings, dry_run=args.dry_run)
        state.head_mouse = HeadMouse(settings)
        print("cursor driving on; turn Head Pointer off so it does not fight the bridge")

    app = AppKit.NSApplication.sharedApplication()
    screen = AppKit.NSScreen.mainScreen()
    window = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
        screen.frame(), NSBorderlessWindowMask, NSBackingStoreBuffered, False
    )
    window.setBackgroundColor_(NSColor.clearColor())
    window.setOpaque_(False)
    window.setLevel_(NSFloatingWindowLevel)
    window.setIgnoresMouseEvents_(True)
    view = CursorTestView.alloc().initWithFrame_andState_(screen.frame(), state)
    window.setContentView_(view)
    window.makeKeyAndOrderFront_(None)
    app.activateIgnoringOtherApps_(True)

    timer_target = TimerTarget.alloc().initWithState_(state)
    timer = AppKit.NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
        1.0 / 30.0, timer_target, "tick:", None, True
    )
    Foundation.NSRunLoop.currentRunLoop().addTimer_forMode_(timer, Foundation.NSDefaultRunLoopMode)

    monitor = AppKit.NSEvent.addLocalMonitorForEventsMatchingMask_handler_(
        NSKeyDownMask, lambda event: handle_key(event, state)
    )

    try:
        app.run()
    finally:
        AppKit.NSEvent.removeMonitor_(monitor)
        timer.invalidate()
        if source is not None:
            source.release()


if __name__ == "__main__":
    main()
