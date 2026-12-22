from __future__ import annotations

import argparse
import functools
import http.server
import json
import socketserver
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from pathlib import Path
from typing import List

from smart_click.actions import LoggingActionSink, MacActionSink
from smart_click.config import Settings
from smart_click.cursor_driver import CursorDriver
from smart_click.diagnostics import Diagnostics
from smart_click import guide
from smart_click.events import FrameSignals, GestureAction
from smart_click.eye_adapter import eye_sample_from_signal
from smart_click.head_mouse import HeadMouse, PointerRange
from smart_click.head_state import HeadStateDetector
from smart_click.parallax_math import EyePoint
from smart_click.point_source import HeadPointerPoint, TrackedPoint
from smart_click.pose_source import EyeTracker
from smart_click.projection import (
    screen_ndc_to_world,
    screen_px_to_ndc,
    stereo_eye_points,
)
from smart_click.state_machine import GestureStateMachine
from smart_click.viewport import mac_fullscreen_viewport

ROOT = Path(__file__).parent
DEFAULT_CALIBRATION = ROOT / "calibration.json"
GUIDE_SAMPLES = ROOT / "guide_samples.json"
VENDOR_PARALLAX = ROOT / "vendor" / "parallax"


def _now_ms() -> float:
    return time.monotonic() * 1000.0


def _demo_signal(
    eyes_closed: bool = False, mouth_open: bool = False
) -> FrameSignals:
    return FrameSignals(
        timestamp_ms=_now_ms(),
        left_open=not eyes_closed,
        right_open=not eyes_closed,
        left_visible=True,
        right_visible=True,
        mouth_open=mouth_open,
        face_found=True,
    )


def _emit(
    actions: List[GestureAction],
    machine: GestureStateMachine,
    sink,
    point_source,
    force: bool = False,
) -> None:
    actions.extend(machine.flush(_now_ms(), force=force))
    for action in actions:
        sink.send(action, point_source.read())


def _display_size_px() -> tuple[int, int]:
    """Screen size in pointer units, from the shared driver helper."""
    from smart_click.cursor_driver import display_size_px

    return display_size_px()


def _log_pose(
    eye: EyePoint,
    settings: Settings,
    point_source: HeadPointerPoint,
    stereo: bool,
) -> None:
    width_px, height_px = _display_size_px()
    viewport = mac_fullscreen_viewport(
        settings.screen_width_mm,
        (width_px, height_px),
        settings.near_m,
        settings.far_m,
    )
    hw, hh = viewport.half_width_m, viewport.half_height_m
    frustum = viewport.frustum(eye)
    eyes = stereo_eye_points(eye, settings.ipd_mm / 1000.0) if stereo else [eye]
    pointer = point_source.read()
    ndc = screen_px_to_ndc(pointer[0], pointer[1], width_px, height_px)
    world = screen_ndc_to_world(eye, ndc[0], ndc[1], -0.2, hw, hh)
    print(
        f"[pose] eye=({eye.x:.3f},{eye.y:.3f},{eye.z:.3f})m "
        f"frustum=({frustum.left:.4f},{frustum.right:.4f},{frustum.bottom:.4f},{frustum.left_top:.4f}) "
        f"pointer_world=({world[0]:.3f},{world[1]:.3f},{world[2]:.3f}) "
        f"eyes={len(eyes)}"
    )


def run_demo(args, settings: Settings) -> None:
    machine = GestureStateMachine(settings)
    sink = LoggingActionSink() if args.dry_run else MacActionSink()
    point_source = HeadPointerPoint()

    print("demo commands: s=single blink, d=double blink, m=mouth, p=pose, r=recenter, q=quit")
    tracker = EyeTracker(settings)
    while True:
        command = input("gesture> ").strip().lower()
        if command in ("q", "quit", "exit"):
            break
        if command == "p":
            _log_pose(tracker.eye, settings, point_source, args.stereo)
            continue
        if command == "r":
            tracker.recenter()
            print("[pose] recentered")
            continue

        actions: List[GestureAction] = []
        if command in ("s", "b", "blink"):
            for closed in (True, True, False):
                actions.extend(machine.update(_demo_signal(eyes_closed=closed)))
                time.sleep(0.05)
        elif command in ("d", "double"):
            for _ in range(2):
                for closed in (True, True, False):
                    actions.extend(machine.update(_demo_signal(eyes_closed=closed)))
                    time.sleep(0.04)
                time.sleep(0.12)
        elif command in ("m", "mouth"):
            for _ in range(settings.mouth_hold_frames + 1):
                actions.extend(machine.update(_demo_signal(mouth_open=True)))
                time.sleep(0.04)
            for _ in range(2):
                actions.extend(machine.update(_demo_signal(mouth_open=False)))
                time.sleep(0.04)
        else:
            print("unknown command")
            continue
        _emit(actions, machine, sink, point_source, force=True)


def _collect(source, seconds: float, fps: int) -> List[FrameSignals]:
    samples: List[FrameSignals] = []
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        signal = source.read()
        if signal.face_found and signal.eyes_usable:
            samples.append(signal)
        time.sleep(1.0 / fps)
    return samples


def _percentile(values: List[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def calibrate(args, settings: Settings) -> None:
    from smart_click.vision_source import VisionFrameSource

    source = VisionFrameSource(settings, args.camera_index)
    try:
        print("Neutral face, eyes open, mouth closed for 3 seconds...")
        neutral = _collect(source, 3.0, settings.target_fps)
        print("Open your mouth for 2 seconds...")
        mouth = _collect(source, 2.0, settings.target_fps)
        print("Blink normally 3 times...")
        blinks = _collect(source, 4.0, settings.target_fps)
    finally:
        source.release()

    neutral_eye = statistics.median(
        [(s.left_eye_ratio + s.right_eye_ratio) / 2 for s in neutral]
        or [settings.eye_closed_max * 2]
    )
    blink_eye = _percentile(
        [(s.left_eye_ratio + s.right_eye_ratio) / 2 for s in blinks], 0.1
    ) or neutral_eye * 0.25
    neutral_mouth = statistics.median(
        [s.mouth_ratio for s in neutral] or [settings.mouth_open_min * 0.8]
    )
    open_mouth = _percentile([s.mouth_ratio for s in mouth], 0.9) or neutral_mouth
    face_width = statistics.median(
        [s.face_width_norm for s in neutral] or [settings.face_ref_width_norm]
    )

    settings.eye_closed_max = min(0.30, max(0.03, (neutral_eye + blink_eye) / 2))
    settings.mouth_open_min = min(
        0.80, max(0.10, (neutral_mouth + open_mouth) / 2)
    )
    settings.face_ref_width_norm = face_width
    settings.save(args.calibration)
    print(f"saved {args.calibration}")
    print(
        f"eye_closed_max={settings.eye_closed_max:.3f} "
        f"mouth_open_min={settings.mouth_open_min:.3f} "
        f"face_ref_width_norm={settings.face_ref_width_norm:.3f}"
    )


CURSOR_SWEEP_SECONDS = 12.0
CURSOR_SWEEP_HINT = (
    "Move your head in a slow big circle: far left, far right, up, down, "
    "and the corners. Keep your whole face in view."
)
MIN_CURSOR_SPAN = 0.02
CURSOR_EDGE_PERCENTILE = 0.03


def _nose_samples(
    source, seconds: float, fps: int
) -> list[tuple[float, float, float | None]]:
    """Nose position plus the side asymmetry of each usable frame."""
    samples: list[tuple[float, float, float | None]] = []
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        signal = source.read()
        if signal.face_found and signal.nose_visible:
            width = max(signal.face_width_norm, 1e-6)
            asymmetry = None
            if signal.ears_visible:
                asymmetry = (
                    abs(signal.nose_x - signal.ear_left_x)
                    - abs(signal.nose_x - signal.ear_right_x)
                ) / width
            samples.append((signal.nose_x, signal.nose_y, asymmetry))
        time.sleep(1.0 / fps)
    return samples


def _asymmetry_at_center(
    samples: list[tuple[float, float, float | None]], center_x: float
) -> float:
    """Fit side asymmetry against nose x, then read it at the neutral point.

    A sweep is rarely even, so its plain median is not the neutral pose. The
    fit removes that sweep bias.
    """
    pairs = [(point[0], point[2]) for point in samples if point[2] is not None]
    if len(pairs) < 8:
        return 0.0
    mean_x = sum(x for x, _ in pairs) / len(pairs)
    mean_a = sum(a for _, a in pairs) / len(pairs)
    variance = sum((x - mean_x) ** 2 for x, _ in pairs)
    if variance < 1e-9:
        return mean_a
    slope = sum((x - mean_x) * (a - mean_a) for x, a in pairs) / variance
    return mean_a + slope * (center_x - mean_x)


def _edge(samples: list[tuple[float, float]], index: int, fraction: float) -> float:
    values = sorted(point[index] for point in samples)
    position = min(len(values) - 1, max(0, round((len(values) - 1) * fraction)))
    return values[position]


def calibrate_cursor(args, settings: Settings) -> None:
    """Learn the nose range so the full head travel covers the full screen.

    One free sweep is used instead of timed holds, so the user does not have
    to match a rhythm. Outliers are trimmed with percentiles.
    """
    from smart_click.vision_source import VisionFrameSource

    source = VisionFrameSource(settings, args.camera_index)
    try:
        print(CURSOR_SWEEP_HINT, flush=True)
        samples = _nose_samples(source, CURSOR_SWEEP_SECONDS, settings.target_fps)
    finally:
        source.release()

    if len(samples) < 30:
        print(f"only {len(samples)} nose samples; keep the face in view and retry")
        return

    low, high = CURSOR_EDGE_PERCENTILE, 1.0 - CURSOR_EDGE_PERCENTILE
    # A front camera mirrors the user: head-left is the larger image x.
    settings.head_left_x = _edge(samples, 0, high)
    settings.head_right_x = _edge(samples, 0, low)
    settings.head_up_y = _edge(samples, 1, high)
    settings.head_down_y = _edge(samples, 1, low)
    settings.nose_center_x = statistics.median(point[0] for point in samples)
    settings.nose_center_y = statistics.median(point[1] for point in samples)
    settings.ear_bias = _asymmetry_at_center(samples, settings.nose_center_x)
    print(
        f"nose range from {len(samples)} samples: "
        f"x {settings.head_right_x:.3f}..{settings.head_left_x:.3f} "
        f"y {settings.head_down_y:.3f}..{settings.head_up_y:.3f}"
    )
    span_x, span_y = PointerRange(
        head_left_x=settings.head_left_x,
        head_right_x=settings.head_right_x,
        head_up_y=settings.head_up_y,
        head_down_y=settings.head_down_y,
        center_x=settings.nose_center_x,
        center_y=settings.nose_center_y,
    ).spans()
    if span_x < MIN_CURSOR_SPAN or span_y < MIN_CURSOR_SPAN:
        print(
            f"head range too small (x={span_x:.3f} y={span_y:.3f}); "
            f"move further and run it again"
        )
        return

    settings.save(args.calibration)
    print(f"saved {args.calibration}")
    print(
        f"head_left_x={settings.head_left_x:.3f} "
        f"head_right_x={settings.head_right_x:.3f} "
        f"head_up_y={settings.head_up_y:.3f} "
        f"head_down_y={settings.head_down_y:.3f}"
    )
    print(
        f"centre=({settings.nose_center_x:.3f},{settings.nose_center_y:.3f}) "
        f"ear_bias={settings.ear_bias:.3f}"
    )
    print("check it: python3 main.py --mode camera --drive-cursor --dry-run --hud")
    print("if the pointer moves the wrong way, add --invert-x or --invert-y")
    print("if the pointer drifts, recenter it with key r in cursor_test.py")


GUIDE_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Head cursor guide</title>
<style>
html,body{margin:0;height:100%;background:#0b0f14;overflow:hidden;cursor:crosshair}
canvas{display:block}
#msg{position:fixed;left:24px;top:20px;color:#cfe3f0;font:14px Menlo,monospace;white-space:pre}
#intro{position:fixed;inset:0;display:flex;align-items:center;justify-content:center;
  background:#0b0f14;color:#cfe3f0;font:18px Menlo,monospace;text-align:center;line-height:1.6}
</style></head>
<body><canvas id="c"></canvas><div id="msg"></div>
<div id="intro">Click to go full screen and start.<br>Follow the ball with your head.<br>The ball moves only while the cursor is on it.</div>
<script>
const c=document.getElementById('c'),x=c.getContext('2d'),m=document.getElementById('msg'),
      intro=document.getElementById('intro');
const dpr=()=>devicePixelRatio||1;
function size(){c.width=innerWidth*dpr();c.height=innerHeight*dpr();
  c.style.width=innerWidth+'px';c.style.height=innerHeight+'px';}
addEventListener('resize',size);size();
function toCanvas(p){return [p[0]*dpr(),p[1]*dpr()];}
function draw(s){
  x.clearRect(0,0,c.width,c.height);
  const d=dpr();
  if(s.path_px){x.strokeStyle='#20303e';x.lineWidth=2*d;x.beginPath();
    s.path_px.forEach((p,i)=>{const q=toCanvas(p);i?x.lineTo(q[0],q[1]):x.moveTo(q[0],q[1]);});
    x.stroke();}
  if(s.target_px){const t=toCanvas(s.target_px),on=s.phase!=='follow'||s.on_path;
    const col=on?'#37e0a0':'#e0762f';
    x.fillStyle=col;x.beginPath();x.arc(t[0],t[1],8*d,0,7);x.fill();
    x.strokeStyle=col;x.lineWidth=1*d;x.beginPath();x.arc(t[0],t[1],24*d,0,7);x.stroke();}
  if(s.progress!==undefined){x.fillStyle='#20303e';x.fillRect(0,c.height-10*d,c.width*(s.progress||0),10*d);}
  m.textContent=s.message||'';
}
async function loop(){
  const q='x='+screenX+'&y='+screenY+'&w='+innerWidth+'&h='+innerHeight+
          '&sw='+screen.width+'&sh='+screen.height;
  try{const r=await fetch('/state?'+q);draw(await r.json());}catch(e){}
  setTimeout(loop,50);
}
intro.addEventListener('click',async()=>{
  intro.style.display='none';
  try{await document.documentElement.requestFullscreen();}catch(e){}
  size();loop();
});
</script></body></html>
"""


def _to_page(
    point_ndc: tuple[float, float],
    view: dict[str, float],
    size_px: tuple[int, int],
) -> list[float]:
    """Screen NDC -> CSS pixels inside the browser page."""
    px = guide.ndc_to_px(point_ndc, size_px)
    scale_x = size_px[0] / max(view["sw"], 1.0)
    scale_y = size_px[1] / max(view["sh"], 1.0)
    return [
        px[0] / max(scale_x, 1e-6) - view["x"],
        px[1] / max(scale_y, 1e-6) - view["y"],
    ]


class _GuideHandler(http.server.BaseHTTPRequestHandler):
    provider = staticmethod(lambda params: {})

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        path, _, query = self.path.partition("?")
        if path.startswith("/state"):
            params = dict(urllib.parse.parse_qsl(query))
            body = json.dumps(self.provider(params)).encode("utf-8")
            content_type = "application/json"
        else:
            body = GUIDE_PAGE.encode("utf-8")
            content_type = "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def run_guide(args, settings: Settings) -> None:
    """Guided calibration: follow a thin path with the head-driven cursor.

    The page shows the path and the target. The app records the nose point at
    each frame and fits the map from those pairs.
    """
    from smart_click.vision_source import VisionFrameSource

    plan = guide.GuidePlan()
    size_px = _display_size_px()
    published = {
        "phase": "waiting",
        "target": [plan.path[0][0], plan.path[0][1]],
        "path": [list(point) for point in plan.path],
        "message": "waiting for the page",
        "progress": 0.0,
    }
    lock = threading.Lock()
    page_seen = [False]
    view = {
        "x": 0.0,
        "y": 0.0,
        "w": float(size_px[0]),
        "h": float(size_px[1]),
        "sw": float(size_px[0]),
        "sh": float(size_px[1]),
    }

    def provider(params):
        page_seen[0] = True
        for key in view:
            if key in params:
                try:
                    view[key] = float(params[key])
                except ValueError:
                    pass
        with lock:
            state = dict(published)
        state["path_px"] = [_to_page(point, view, size_px) for point in plan.path]
        state["target_px"] = _to_page(tuple(published["target"]), view, size_px)
        return state

    handler = type("GuideHandler", (_GuideHandler,), {"provider": staticmethod(provider)})
    port = args.port + 1
    server = socketserver.ThreadingTCPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()

    url = f"http://127.0.0.1:{port}/"
    print(f"guide page: {url}", flush=True)
    print("click the page for full screen, then follow the green dot", flush=True)
    webbrowser.open(url)

    source = VisionFrameSource(settings, args.camera_index)
    driver = CursorDriver(settings, size_px=size_px, dry_run=args.dry_run)
    # The guide measures the map itself, so it runs without the forward guess.
    head_mouse = HeadMouse(settings, predict=False)
    samples: list[guide.FitSample] = []
    wait_start = time.monotonic()
    try:
        while not page_seen[0] and time.monotonic() - wait_start < 45.0:
            time.sleep(0.05)
        start = time.monotonic()
        last = start
        progress = guide.Progress()
        tolerance_px = plan.on_path_px(size_px)
        frames = 0
        on_line = 0
        print("on-line distance: %.0fpx" % tolerance_px, flush=True)
        while True:
            now = time.monotonic()
            dt = now - last
            last = now
            elapsed = now - start
            if elapsed > plan.countdown_s + 240.0:
                print("time limit reached", flush=True)
                break

            following = elapsed >= plan.countdown_s
            target = progress.target(plan) if following else plan.path[0]
            signal = source.read()
            ndc = head_mouse.update(signal)
            error = float("inf")
            if ndc is not None:
                point = driver.move_ndc(ndc[0], ndc[1])
                error = guide.error_px(point, target, size_px)
                if following and error <= tolerance_px:
                    samples.append(
                        guide.FitSample(
                            signal.nose_x,
                            signal.nose_y,
                            target[0],
                            target[1],
                            error,
                        )
                    )

            if following:
                frames += 1
                if error <= tolerance_px:
                    on_line += 1
                progress.advance(plan, error, tolerance_px, dt)
                if progress.done(plan):
                    break
                if progress.stopped_s > 6.0:
                    print("off the line for too long; stopping early", flush=True)
                    break
                message = (
                    "on the line: the ball moves"
                    if progress.on_path
                    else "off the line: move the cursor onto the ball"
                )
            else:
                message = f"get ready in {plan.countdown_s - elapsed:.0f}"

            with lock:
                published.update(
                    phase="follow" if following else "countdown",
                    target=[target[0], target[1]],
                    progress=progress.progress(plan),
                    on_path=progress.on_path,
                    message=message,
                )
            time.sleep(1.0 / settings.target_fps)
    except KeyboardInterrupt:
        print("stopped early", flush=True)
    finally:
        source.release()
        with lock:
            published.update(progress=1.0, message="done; check the terminal")
        time.sleep(0.5)
        server.shutdown()
        server.server_close()

    if not samples:
        print("no samples recorded; nothing saved")
        return

    if frames:
        print(
            f"run took {time.monotonic() - start:.0f}s, on the line "
            f"{100.0 * on_line / frames:.0f}% of frames",
            flush=True,
        )
    _save_guide_samples(samples)
    _finish_guide(samples, settings, size_px, args)


def _save_guide_samples(samples: list[guide.FitSample]) -> None:
    payload = [
        {
            "nose_x": sample.nose_x,
            "nose_y": sample.nose_y,
            "target_x": sample.target_x,
            "target_y": sample.target_y,
            "error_px": sample.error_px,
        }
        for sample in samples
    ]
    GUIDE_SAMPLES.write_text(json.dumps(payload))


def _finish_guide(samples, settings: Settings, size_px, args) -> None:
    tolerance_px = guide.ON_PATH_FRACTION * max(size_px)
    suggestion = guide.suggest_map(samples, settings, size_px, tolerance_px)
    if suggestion is None:
        print(
            f"samples={len(samples)} but too few were close to the path; "
            f"nothing saved"
        )
        return

    print(
        f"samples={len(samples)} used={suggestion.used_samples} "
        f"path error before={suggestion.rms_before_px:.0f}px "
        f"after={suggestion.rms_after_px:.0f}px",
        flush=True,
    )
    if not guide.span_ok(suggestion):
        print("fitted head range is too small; nothing saved")
        return
    max_error_px = 0.08 * max(size_px)
    improved = suggestion.rms_after_px < 0.7 * suggestion.rms_before_px
    if suggestion.rms_after_px > max_error_px or not improved:
        print(
            f"fit did not settle (nothing saved). Samples kept in "
            f"{GUIDE_SAMPLES.name}; refit with --mode guide --fit-only"
        )
        return

    guide.apply_suggestion(settings, suggestion)
    settings.save(args.calibration)
    print(f"saved {args.calibration}", flush=True)
    print(
        f"head_left_x={settings.head_left_x:.3f} "
        f"head_right_x={settings.head_right_x:.3f} "
        f"head_up_y={settings.head_up_y:.3f} "
        f"head_down_y={settings.head_down_y:.3f} "
        f"centre=({settings.nose_center_x:.3f},{settings.nose_center_y:.3f})"
    )
    print("check it: python3 main.py --mode camera --drive-cursor --hud")


def run_fit_only(args, settings: Settings) -> None:
    """Refit the map from the samples of the last guided run."""
    if not GUIDE_SAMPLES.exists():
        print(f"no samples at {GUIDE_SAMPLES.name}; run --mode guide first")
        return
    rows = json.loads(GUIDE_SAMPLES.read_text())
    samples = [guide.FitSample(**row) for row in rows]
    _finish_guide(samples, settings, _display_size_px(), args)


def run_camera(args, settings: Settings) -> None:
    from smart_click.vision_source import VisionFrameSource

    source = VisionFrameSource(settings, args.camera_index)
    machine = GestureStateMachine(settings)
    sink = MacActionSink(dry_run=args.dry_run)
    tracker = EyeTracker(settings)
    diagnostics = Diagnostics()

    driver = (
        CursorDriver(settings, dry_run=args.dry_run) if args.drive_cursor else None
    )
    head_mouse = HeadMouse(settings) if args.drive_cursor else None
    head_state = HeadStateDetector(settings)
    point_source = TrackedPoint() if args.drive_cursor else HeadPointerPoint()
    if args.drive_cursor:
        print(
            "cursor driving on; turn Head Pointer off so it does not fight the bridge",
            flush=True,
        )

    record_file = None
    if getattr(args, "record_jsonl", None):
        record_file = args.record_jsonl.open("w", encoding="utf-8")
        print(f"recording detection signals to {args.record_jsonl}", flush=True)

    print("camera watcher running; Ctrl-C to stop", flush=True)
    frame = 0
    previous = time.monotonic()
    try:
        while True:
            now = time.monotonic()
            dt = max(1e-3, now - previous)
            previous = now

            signal = source.read()
            if record_file is not None:
                from dataclasses import asdict
                import json as _json

                record_file.write(_json.dumps(asdict(signal)) + "\n")
                record_file.flush()
            diagnostics.frame(
                now * 1000.0,
                camera_frame=True,
                face_found=signal.face_found,
            )
            sample = eye_sample_from_signal(signal, settings)
            if sample is None:
                tracker.on_face_miss(now)
            else:
                tracker.add_sample(sample, points=signal.face_points)
            eye = tracker.update(now, dt)

            head_state.update(signal)
            if head_mouse is not None and driver is not None:
                ndc = head_mouse.update(signal)
                if ndc is not None:
                    point_source.set(*driver.move_ndc(ndc[0], ndc[1]))

            if not args.no_actions:
                actions = machine.update(signal)
                _emit(actions, machine, sink, point_source)

            if frame % 15 == 0:
                if args.pose:
                    _log_pose(eye, settings, point_source, args.stereo)
                if args.hud:
                    pointer = point_source.read()
                    print(
                        f"[hud] {diagnostics.summary()} "
                        f"ptr={pointer[0]:.0f},{pointer[1]:.0f} "
                        f"head={head_state.state} yaw={signal.yaw_deg:+.0f} pitch={signal.pitch_deg:+.0f} "
                        f"nose={'ok' if signal.nose_visible else '-'} "
                        f"eyes={'ok' if signal.eyes_usable else '-'} mouth={signal.mouth_ratio:.2f} "
                        f"luma={signal.frame_luma:.0f}{'*' if signal.enhanced else ''} "
                        f"q={signal.face_confidence:.2f}{'?' if not signal.face_confidence_known else ''}",
                        flush=True,
                    )
            frame += 1
            time.sleep(max(0.0, 1.0 / settings.target_fps - dt))
    except KeyboardInterrupt:
        print("stopped")
    finally:
        source.release()
        if record_file is not None:
            record_file.close()


def run_parallax(args) -> None:
    if not VENDOR_PARALLAX.exists():
        raise RuntimeError(f"vendored parallax repo missing at {VENDOR_PARALLAX}")

    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

    handler = functools.partial(QuietHandler, directory=str(VENDOR_PARALLAX))
    with socketserver.ThreadingTCPServer(("127.0.0.1", args.port), handler) as server:
        url = f"http://127.0.0.1:{args.port}/index.html"
        print(f"serving vendored parallax at {url}")
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("stopped")


def run_smoke() -> None:
    script = VENDOR_PARALLAX / "tests" / "smoke.py"
    subprocess.run([sys.executable, str(script)], check=True, cwd=VENDOR_PARALLAX)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=[
            "demo",
            "camera",
            "calibrate",
            "calibrate-cursor",
            "guide",
            "parallax",
            "smoke",
        ],
        default="demo",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--no-actions",
        action="store_true",
        help="Drive the pointer only; emit no clicks or dictation actions.",
    )
    parser.add_argument("--camera-index", type=int, default=None)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--pose", action="store_true")
    parser.add_argument("--drive-cursor", action="store_true")
    parser.add_argument("--invert-x", action="store_true")
    parser.add_argument("--invert-y", action="store_true")
    parser.add_argument(
        "--predict-ms",
        type=float,
        default=None,
        help="Forward guess lead in milliseconds (0 turns it off).",
    )
    parser.add_argument("--hud", action="store_true")
    parser.add_argument(
        "--record-jsonl",
        type=Path,
        default=None,
        help="Save per-frame detection signals for offline evaluation.",
    )
    parser.add_argument("--stereo", action="store_true")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--fit-only", action="store_true")
    args = parser.parse_args()

    settings = Settings.load(args.calibration)
    if args.camera_index is not None:
        settings.camera_index = args.camera_index
    if args.invert_x:
        settings.cursor_invert_x = True
    if args.invert_y:
        settings.cursor_invert_y = True
    if args.predict_ms is not None:
        settings.cursor_predict_ms = max(0.0, args.predict_ms)

    if args.mode == "demo":
        run_demo(args, settings)
    elif args.mode == "calibrate":
        calibrate(args, settings)
    elif args.mode == "calibrate-cursor":
        calibrate_cursor(args, settings)
    elif args.mode == "guide":
        if args.fit_only:
            run_fit_only(args, settings)
        else:
            run_guide(args, settings)
    elif args.mode == "parallax":
        run_parallax(args)
    elif args.mode == "smoke":
        run_smoke()
    else:
        run_camera(args, settings)


if __name__ == "__main__":
    main()
