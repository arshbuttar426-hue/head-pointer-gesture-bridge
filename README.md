# Head Pointer Gesture Bridge

macOS **Head Pointer** stays the cursor engine. This project adds a gesture
state machine around its single pointer point, and ports the reusable logic from
`vendor/parallax` (the repo behind the ElstonWorks head-tracking demo) into the
Python bridge.

## What is integrated

- **Cursor driving** — the tracker can move the pointer itself. It locks onto
  the **nose tip** (a steady point that moves with the whole head), smooths it
  with a One Euro filter, and maps the **calibrated** head range onto the full
  screen. Blink and mouth clicks then fire at the driven pointer position.
- **Head direction state** — the two ends of the face outline stand in for the
  ears (Apple Vision has no ear landmarks). When one side compresses toward the
  nose, the head turned that way. When both sides stay open and the ear line
  moves up or down, the move is a nod or roll. States: `front`, `turn_left`,
  `turn_right`, `circular`. The nose stays the only pointing signal; the state
  is shown in the HUD.

- **Native pointer + actions** — `HeadPointerPoint` reads the one cursor point;
  `MacActionSink` posts Quartz clicks at that point. Blink/double-blink/mouth
  gestures come from Apple Vision landmarks. Native blink/open-mouth Alternate
  Pointer Actions must be off to avoid double clicks.
- **Full head-tracking layer** (from `parallax/index.html`) — One Euro filters,
  velocity extrapolation, horizon stabilization (`levelY`/`depthBias`),
  face-loss recovery, reacquisition, and eye-point prediction.
- **3D-in-2D math** — off-axis frustum, screen/window back-projection, physical
  viewport offsets, floor-mirror frustum, stereo eye separation.
- **Stereo subsystem** — ray observation, rectification, triangulation, two-stop
  rig fit, pitch/yaw solve, frame-skew alignment, stability checks, profile
  validation.
- **Hand layer** — rigid palm depth fit, finger extension/cues, stable-ID
  assignment, One Euro hand filters, aim/grab/carry, push/sweep, throw release,
  sub-stepped physics, and optional side-camera reach assist.
- **Diagnostics** — rolling FPS/camera/face rates and inference timing.
- **Vendored demos** — the original browser repo is kept under `vendor/parallax`
  for reference and can be served locally.

Browser-only parts (Three.js scene, WebGL shaders, DOM UI, MediaPipe/WASM,
`getUserMedia`) are intentionally not ported. Nothing is uploaded; camera frames
stay local. FaceID/TrueDepth is not exposed to normal Mac apps, so the bridge
uses the webcam + Vision, with yaw gating for hidden eyes.

## Setup

1. Enable Head Pointer: System Settings → Accessibility → Motor → Pointer
   Control → Head pointer. Turn Head Pointer **off** when you use
   `--drive-cursor`, so the two do not fight over the pointer.
2. Turn **off** native Alternate Pointer Actions for blink/open-mouth.
3. Grant the terminal/Python binary **Accessibility** and **Camera** access.
4. `python3 -m pip install -r requirements.txt`
5. Fine-tune the map: `python3 main.py --mode guide`. A browser page opens
   with a ball on a thin path. **The ball moves only while the cursor is on
   it**, so every saved sample is a clean point. The app then fits the map to
   your own travel and reports the path error before and after. It keeps the
   raw samples in `guide_samples.json`; `--fit-only` refits them.
6. Coarse head range: `python3 main.py --mode calibrate-cursor`.
   Move the head in one slow big circle for 12 seconds. The sweep learns the
   left, right, up and down edges, the neutral centre, and the neutral side
   bias. The saved range maps that travel onto the full screen. A posture
   change is handled by the centre lock at start, or by key `r` in
   `cursor_test.py`.

## Use

```sh
# state machine + pointer (no camera)
python3 main.py --mode demo --dry-run

# per-user thresholds for blink/mouth pitches
python3 main.py --mode calibrate

# learn the head range for cursor driving (nose anchor)
python3 main.py --mode calibrate-cursor

# guided fine-tune: follow a thin path in the browser with the cursor
python3 main.py --mode guide

# refit the map from the samples of the last guided run
python3 main.py --mode guide --fit-only

# camera watcher, no clicks
python3 main.py --mode camera --dry-run --pose --hud

# drive the pointer from the head and click with blinks (no Head Pointer)
python3 main.py --mode camera --drive-cursor --dry-run --hud
python3 main.py --mode camera --drive-cursor

# live clicks at the native Head Pointer location
python3 main.py --mode camera

# on-screen cursor test overlay (synthetic gestures, no camera)
python3 cursor_test.py --dry-run --no-camera

# overlay while the bridge drives the pointer from the tracked nose
python3 cursor_test.py --dry-run --drive-cursor

# full test: native cursor + webcam Vision gestures + parallax head tracking
python3 cursor_test.py --dry-run
python3 cursor_test.py               # live clicks at the native cursor

# run the original offline demos from the vendored repo
python3 main.py --mode parallax
python3 main.py --mode smoke   # needs playwright + Chrome
```

Demo commands: `s` single blink, `d` double blink, `m` mouth, `p` pose, `r`
recenter, `q` quit.

Cursor-test keys: `b` blink, `d` double blink, `m` mouth, `r` recenter, `p`
toggle pose overlay, `q` quit. The overlay draws the native pointer (cyan),
the tracked eye point (green), projected 3D targets (purple), live gesture
actions, hit counts, and rate diagnostics. Clicking a projected target counts
a hit; remove `--dry-run` to post real clicks at the Head Pointer location.

## Layout

- `smart_click/state_machine.py` — blink/double-blink/mouth timing.
- `smart_click/vision_source.py` — OpenCV frame → Vision landmarks → signals.
- `smart_click/head_mouse.py` — nose range map, centre lock and smoothed
  head-to-screen pointer.
- `smart_click/head_state.py` — front / turn / circular state from the face
  outline ends.
- `smart_click/guide.py` — guided path, sample filtering and the map fit.
- `smart_click/eye_adapter.py` — Vision face box or nose tip → parallax-style
  eye sample.
- `smart_click/pose_source.py` — filters, prediction, stabilization, recovery.
- `smart_click/projection.py`, `viewport.py` — off-axis frustum and 3D↔2D math.
- `smart_click/stereo_math.py`, `hand_math.py` — stereo rig and hand gesture math.
- `smart_click/interaction.py`, `physics.py` — aim/grab/carry, forces, shapes.
- `smart_click/side_reach.py` — optional side-camera depth/reach assist.
- `smart_click/diagnostics.py` — rate/HUD accounting.
- `vendor/parallax/` — untouched upstream repo for reference.

Handy (STT) is still deferred: `DICTATION_TOGGLE` only logs. It will be a single
action-sink branch at `Option+Space` once the core is verified.
