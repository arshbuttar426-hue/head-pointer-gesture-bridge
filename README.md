<div align="center">

# Head Pointer Gesture Bridge

**Hands-free cursor control for macOS — native Head Pointer gestures, plus a calibrated nose-driven cursor you can actually aim.**

[![CI](https://github.com/arshbuttar426-hue/head-pointer-gesture-bridge/actions/workflows/ci.yml/badge.svg)](https://github.com/arshbuttar426-hue/head-pointer-gesture-bridge/actions/workflows/ci.yml)
![platform](https://img.shields.io/badge/platform-macOS-black)
![python](https://img.shields.io/badge/python-3.14-3776AB?logo=python&logoColor=white)
![camera](https://img.shields.io/badge/camera-local_only-2ea44f)
![license](https://img.shields.io/badge/license-MIT-blue)

<br>

<img src="docs/overview.svg" alt="Head Pointer Gesture Bridge overview" width="960">

</div>

---

## Why this exists

macOS Head Pointer can move a cursor, but its built-in blink/mouth actions are fragile: a head turn hides one eye and the system can read it as a deliberate click. This project keeps the single pointer point as the source of truth and wraps it in a **calibrated, guarded gesture layer** — with a second mode that drives the pointer itself from a smoothed nose anchor.

No cloud. No FaceID stream (not exposed to normal Mac apps). Just the webcam + Apple Vision, local math, and Quartz events.

## What you get

| | |
|---|---|
| **Nose-driven cursor** | Maps the nose tip (stable through blinks) to the full screen with a learned head range, One Euro smoothing, auto-center, recenter, and optional capped velocity lead. |
| **Guided calibration** | A browser path-follow session records clean nose↔target samples (the ball only moves while you're on it), then least-squares fits the map and reports error before/after. |
| **Gesture actions** | Blink → click, double-blink → double-click, mouth-open → dictation hook (Handy deferred). Timed, debounced, yaw/quality gated so a hidden eye can't misfire. |
| **Head direction state** | `front / turn_left / turn_right / circular / unknown` from face-outline ear proxies + nose/ear geometry, frame-held to resist noise. |
| **Parallax-grade math** | Ported core from [`Lukeelston/parallax`](https://github.com/Lukeelston/parallax) (vendored): One Euro filters, prediction, horizon stabilization, face-loss recovery, off-axis projection, stereo, hand/reach/physics primitives. |
| **Live test overlay** | Transparent on-screen HUD: pointer, tracked eye, projected 3D targets, hit counts, gesture log, FPS/camera/face diagnostics. |

## How it works

```mermaid
flowchart LR
    A[Webcam frame] --> B[Apple Vision landmarks]
    B --> C{Mode}
    C -->|drive-cursor| D[HeadMouse\nnose range → NDC]
    D --> E[CursorDriver\nQuartz mouse move]
    C -->|native| F[HeadPointerPoint\nQuartz cursor read]
    B --> G[GestureStateMachine\nblink / double / mouth]
    E --> H[MacActionSink\nclick at pointer]
    F --> H
    G --> H
    B --> I[HeadStateDetector\nfront / turn / circular]
    B --> J[EyeTracker + recovery\npose / projection / diagnostics]
```

## Quick start

```sh
# 1) install
python3 -m pip install -r requirements.txt

# 2) learn your head range (slow big circle, ~12s)
python3 main.py --mode calibrate-cursor

# 3) fine-tune the map (follow the ball in the browser)
python3 main.py --mode guide

# 4) drive the cursor + gestures (turn macOS Head Pointer OFF for this mode)
python3 main.py --mode camera --drive-cursor --dry-run --hud
python3 main.py --mode camera --drive-cursor
```

> [!IMPORTANT]
> **Before live clicks:** turn **off** macOS Alternate Pointer Actions for blink/open-mouth (avoids double-firing). Grant the terminal **Accessibility** + **Camera** access. When using `--drive-cursor`, disable macOS Head Pointer so the two don't fight.

## Modes & commands

```sh
python3 main.py --mode demo --dry-run                 # state machine only, no camera
python3 main.py --mode calibrate                      # tune blink/mouth thresholds
python3 main.py --mode calibrate-cursor               # learn head range (nose anchor)
python3 main.py --mode guide                          # guided browser path-fit
python3 main.py --mode guide --fit-only               # refit from guide_samples.json
python3 main.py --mode camera --dry-run --pose --hud  # watch signals, no clicks
python3 main.py --mode camera --drive-cursor --hud    # bridge moves pointer
python3 main.py --mode camera                         # click at native Head Pointer

python3 cursor_test.py --dry-run --no-camera          # overlay, synthetic gestures
python3 cursor_test.py --dry-run --drive-cursor       # overlay + bridge-driven cursor
python3 cursor_test.py --dry-run                      # overlay + camera + native pointer
```

| Context | Keys |
|---|---|
| `demo` | `s` single blink · `d` double · `m` mouth · `p` pose · `r` recenter · `q` quit |
| `cursor_test.py` overlay | `b` blink · `d` double · `m` mouth · `r` recenter · `p` pose overlay · `q` quit |

Useful flags: `--drive-cursor`, `--invert-x/--invert-y`, `--predict-ms <ms>` (0 = off), `--hud`, `--pose`, `--dry-run`, `--camera-index`, `--calibration`.

## Project layout

```text
main.py                  CLI modes (demo/camera/calibrate/guide/parallax)
cursor_test.py           transparent macOS overlay test app
smart_click/
  head_mouse.py          nose range map, auto-center, smoothing, lead
  cursor_driver.py       NDC → screen points, Quartz mouse-move posting
  state_machine.py       blink / double-blink / mouth timing + gating
  vision_source.py       OpenCV frame → Apple Vision landmarks → signals
  head_state.py          front/turn/circular from ear-proxy geometry
  guide.py               guided path, sample filter, least-squares map fit
  eye_adapter.py         face/nose → eye sample
  pose_source.py         One Euro + prediction + stabilization + recovery
  projection.py          off-axis frustum / mirror / world↔screen
  viewport.py            physical screen/window math
  stereo_math.py         stereo rig / rectify / triangulate / solve
  hand_math.py           palm/extension/cues/assignment (ported math)
  side_reach.py          optional side-camera reach assist
  interaction.py         aim/grab/carry/push/sweep
  physics.py             sub-stepped floaters
  diagnostics.py         rolling FPS/camera/face/infer rates
vendor/parallax/         upstream Lukeelston/parallax demo (reference)
tests/                   181 unit tests (pure-Python, CI-safe)
```

## Quality & safety

- **181 tests** covering state machine, pose/recovery, projection, stereo, hand, interaction, physics, guide fit, cursor mapping, config hardening.
- **Hardened config:** clamped ranges, bad-JSON/type coercion, atomic save, NaN/inf guards on cursor/fit paths.
- **Gated actions:** yaw/face-quality/eye-visibility gates + hold frames + cooldowns to prevent hidden-eye false clicks.
- **Local-only:** frames never leave the machine. `calibration.json` / `guide_samples.json` are personal and gitignored.

## Detection data & tuning (open datasets)

Detection-first, no gestures added. Open-license facial-landmark datasets drive geometry guards:

- **WFLW** (98 pts; large pose / illumination / occlusion / blur / expression / makeup) — CC BY-NC 4.0.
- **COCO-WholeBody v1.0 val** (68 face pts) — CC BY 4.0-style annotations (research/non-commercial + commercial contact; images not fetched).
- Reports in [`docs/datasets/`](docs/datasets/README.md); priors in `smart_click/detection_priors.py` (nose box bounds + face-size-scaled jump guard).
- Only datasets with verified open terms are fetched; AFLW2000-3D/300W-LP/MERL-RAV/COFW are excluded for missing open licenses.

Record your own hard cases and evaluate detection:
```sh
python3 scripts/fetch_datasets.py --list
python3 scripts/analyze_wflw.py && python3 scripts/analyze_datasets.py
python3 main.py --mode camera --dry-run --hud --record-jsonl hard_cases.jsonl
python3 scripts/eval_detection.py hard_cases.jsonl
```

## Notes / limits

- macOS only (Quartz/Vision/AppKit). Camera access requires the terminal/Python to be granted permission.
- Native Head Pointer and `--drive-cursor` both move the pointer — use one at a time.
- Hand/stereo/side-reach math is ported and tested; live MediaPipe hand feed is not wired in this build.
- `DICTATION_TOGGLE` is logged only; Handy (`Option+Space`) hookup is the next action-sink step.
- FaceID/TrueDepth is not available to normal apps — by design we use the webcam.

## Credits

- Head-tracking / off-axis / stereo / hand math ported from [Lukeelston/parallax](https://github.com/Lukeelston/parallax) (vendored under `vendor/parallax/` for reference; see its README for original demo context).

## License

[MIT](LICENSE) © Arsh Buttar. Vendored `vendor/parallax/` remains the work of its original author(s).
