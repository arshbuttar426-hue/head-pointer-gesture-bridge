# Parallax

Lean sideways and look behind a floating shape. The monitor stays put while the view changes with your head. In the hands demo, you can also reach out, close your fist around a shape, and move it across the room.

These are the browser experiments behind the [ElstonWorks head-tracking Short](https://www.youtube.com/shorts/zj_pvfk1wuY) and [hand-tracking follow-up](https://www.youtube.com/shorts/Z5BvwXRrvxc). The scenes have evolved since the first clip.

![The hands demo in mouse mode, showing floating shapes in a room overlooking a ringed planet](docs/parallax-view.jpg)

## Try it

Download and extract the repository with **Code → Download ZIP**, or clone it with Git. Open a terminal in the folder containing `index.html`. With Python 3 installed, start a local server.

**Windows**

```powershell
py -m http.server 8000 --bind 127.0.0.1
```

**macOS or Linux**

```sh
python3 -m http.server 8000 --bind 127.0.0.1
```

Open [127.0.0.1:8000](http://127.0.0.1:8000/) in desktop Chrome. Keep the terminal open while you play. Press **Ctrl+C** there when you’re finished. The demos load their dependencies over the internet. There’s no build step.

- **With a webcam**, click **Start camera**, allow access, then lean a little to either side. Hold an open palm over a shape until it lights up. Close your fist, move it, then open your hand to release. A single front-facing webcam is enough.
- **Without a webcam**, press **M** and move the mouse to look around. Hold **Shift** to freeze the viewpoint and aim a virtual hand. While holding Shift, drag a highlighted shape. Scroll to change your reach.

## Pick an example

| File | What to look for |
| --- | --- |
| [head-tracking.html](head-tracking.html) | Start here for the math. Search for `updateOffAxisProjection` to see how eye position changes the view. |
| [crystals.html](crystals.html) | A second scene with optional red/cyan stereo. Press **S** to toggle it. |
| [index.html](index.html) | The full hands demo. Look for `setOffAxis`, `aimTarget`, `carry`, and `stepPhysics` to follow a grab from selection through motion. |

Each file includes its own HTML, CSS and JavaScript. To open a different example, use the links on the start screen or append the filename to the local server address.

## How the window works

Imagine tracing a line from your eye through each corner of the screen. Those four lines bound the part of the room you can see. Lean right and you see more of the room behind the left edge of the frame. An object exactly on the screen plane stays put.

The screen is centered at `z = 0`. For an eye at `(ex, ey, ez)` and a screen with half-width `hw` and half-height `hh`, the four edges project onto the near plane like this.

```js
const k = near / ez;
const left   = (-hw - ex) * k;
const right  = ( hw - ex) * k;
const bottom = (-hh - ey) * k;
const top    = ( hh - ey) * k;
camera.projectionMatrix.makePerspective(left, right, top, bottom, near, far);
```

The virtual camera follows the eye and keeps looking straight ahead. This technique is often called **off-axis projection** or **fish tank VR**. If you like this effect, look up Johnny Chung Lee’s Wii Remote head-tracking demo.

## Getting a better result

In the hands demo, press **F** for fullscreen, enter your monitor’s visible width in millimeters, and set the camera height above the center of the display. Sit in your normal position and press **R** to recenter. **H** hides or restores the controls, **V** toggles the camera preview, **X** resets the shapes and **D** shows diagnostics.

Use a well-lit room and keep your face and hand in frame. Depth from one camera is an estimate. Grabbing and moving an object is easier than throwing it. Extra cameras and stereo calibration are experimental.

If the scene stutters, check that graphics acceleration is enabled or try [lite mode](http://127.0.0.1:8000/?quality=lite). If the camera won’t start, check browser permissions and close other apps using the webcam. **Stop camera** ends capture. Hiding the preview or switching to mouse view leaves an active camera running.

## Camera and dependencies

The demo processes frames in your browser. It requests video only. The code doesn’t upload camera images or tracking coordinates. The hands demo saves calibration preferences in the browser’s local storage.

The pages fetch [Three.js](https://threejs.org/) 0.162.0 and [MediaPipe Tasks Vision](https://www.npmjs.com/package/@mediapipe/tasks-vision) 0.10.12 from jsDelivr. The face and hand models load from Google Cloud Storage.

## Browser test

With Python 3 and desktop Chrome installed, run these commands in a Python environment of your choice. Substitute `py` or `python3` for `python` as needed.

```sh
python -m pip install playwright
python tests/smoke.py
```

The test starts a temporary loopback server, uses a simulated camera, and checks the three pages. It exercises mouse interaction, model startup and camera shutdown. Real lighting and tracking quality still depend on your setup.
