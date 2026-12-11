# Veil - Adaptive Screen Privacy for Windows

Veil watches the laptop webcam for people other than the primary user and, when
an observer appears to be looking at the display, draws a click-through,
always-on-top privacy layer over the screen region they can plausibly see. It
never locks the machine and never takes focus.

**Veil is a spatially adaptive privacy *assistance* system, not a directional
privacy display.** A conventional display cannot hide pixels from one viewing
angle while keeping them visible from another through software alone. Veil
reduces casual shoulder-surfing exposure; it cannot guarantee privacy. Blur and
dimming are deterrents, not proof of protection - use secure masking when you
need opaque redaction.

## How it works

```
webcam thread          UI thread (Qt)
┌───────────────┐      ┌──────────────────────────────────────────────┐
│ MediaPipe     │      │ pipeline (20 Hz)                             │
│ FaceLandmarker│ ───► │  tracks → primary vs observer → attention    │
│ 478 landmarks │      │  → spatial estimate → mask field → decision  │
│ iris + pose   │      │  → hysteresis (activation/deactivation)      │
│ tracker       │      │ overlay (30 Hz timer, independent of vision) │
└───────────────┘      │  mask field → capture → compose → paint      │
                       └──────────────────────────────────────────────┘
```

- **Vision** (`veil/vision/`): MediaPipe Face Landmarker (offline `.task`
  model), `solvePnP` head pose (yaw/pitch/roll), approximate gaze from head
  orientation blended with iris offsets, distance from face geometry, and a
  multi-face tracker that keeps identities stable across frames.
- **Primary user** is calibrated once: a scale-normalised geometric descriptor
  is averaged and stored. It is a coarse track-keeping signature, not biometric
  identification - no face images are stored.
- **Spatial engine** (`veil/privacy/masks.py`): projects the gaze ray onto the
  calibrated display plane when confident; otherwise falls back to a broad,
  conservative direction mask based on which side of the camera the observer is
  on. Multiple observers are combined with a soft union, never a harsh sum.
  Region size, intensity and shape are driven by proximity, uncertainty and
  the configured coverage limits.
- **Proximity model** (`observer_proximity`): how dangerous an observer is is
  not linear in metres. Two independent distance cues are combined
  conservatively - metric depth from face geometry *and* the distance implied
  by the observer's apparent face size relative to the primary user's - and
  the closer of the two wins. A face that looks as large as the user's counts
  as right beside them even when depth estimation is noisy, while a small,
  distant face stays low. The falloff is quadratic around the user's own
  distance, and proximity weights both mask intensity and region size.
- **Decision logic** (`veil/decision.py`): continuous threat score with
  exponential smoothing and separate activation/deactivation delays, so brief
  dropouts or looks away do not flicker the overlay.
- **Overlay** (`veil/overlay/`): a Win32 layered, click-through, no-activate,
  tool window (never in the taskbar or Alt-Tab) painted by Qt. Screen content
  is captured with Windows Graphics Capture and the same pixels are really
  blurred/dimmed/redacted; nothing is a fake translucent rectangle.

### Capture recursion

The overlay window sets `WDA_EXCLUDEFROMCAPTURE` (`SetWindowDisplayAffinity`,
verified affinity `0x11`) and is a layered tool window, which Windows Graphics
Capture does not capture. The GDI (`mss`) fallback additionally briefly hides
the overlay during each grab. Captured frames therefore never contain the
overlay itself - verified by capturing with the overlay visible and hidden and
diffing the frames (mean difference 0.0).

## Requirements

- Windows 10 1903+ or Windows 11 (WGC), x64
- Python 3.10 - 3.12 (3.12 tested)
- A webcam
- Integrated graphics are enough (tested on Intel UHD)

## Setup

```bat
setup.bat
```

or manually:

```bat
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The MediaPipe model (`veil/assets/face_landmarker.task`) is bundled; the app
runs fully offline and downloads nothing at runtime.

## Usage

```bat
run.bat
```

- **First run**: click the tray icon → *Calibrate primary user*, and look
  straight at the screen until the notification confirms.
- The tray menu has: protection on/off, force protection, emergency pause
  (default `Ctrl+Alt+P`), calibration, settings and diagnostics.
- **Settings** cover camera selection, processing rate, detection/gaze/head
  sensitivity, observer distance, effect, intensity, softness, coverage,
  delays, animation speed and the hotkey.
- **Diagnostics** (optional, not needed for normal operation) shows the webcam
  feed with landmarks, each face's role, distance, head angles, approximate
  gaze confidence, estimated screen region, FPS, latency, CPU and RAM.

Command line options:

```bat
run.bat --diagnostics            open diagnostics at start
run.bat --manual                 force protection on
run.bat --effect secure_masking  override the privacy effect
run.bat --camera 1              pick webcam index
run.bat --camera demo.jpg        use an image/video file instead of a webcam
```

`--camera <file>` is useful for demos and automated checks without a physical
camera.

## Effects

| Effect | Description |
| --- | --- |
| `gradient_blur` | Strong blur near the observer's attention region, fading outward |
| `gradient_dimming` | Smooth spatially varying dimming |
| `adaptive_masking` | Blends toward sampled background colour so the mask matches the app |
| `combined` | Blur plus adaptive dimming |
| `secure_masking` | Opaque, background-adaptive redaction for strong concealment |

Shapes: radial, feathered rectangle, horizontal and vertical bands.

## Project layout

| Path | Responsibility |
| --- | --- |
| `veil/vision/webcam.py` | Webcam thread, MediaPipe Face Landmarker, snapshots |
| `veil/vision/tracker.py` | Multi-face tracking, primary-user identification |
| `veil/vision/geometry.py` | Head pose, approximate gaze, distance, screen projection |
| `veil/privacy/masks.py` | Spatial privacy engine: observer estimates to mask fields |
| `veil/decision.py` | Threat scoring, activation/deactivation hysteresis |
| `veil/pipeline.py` | Wiring vision to decisions and mask generation |
| `veil/capture.py` | WGC screen capture with GDI fallback |
| `veil/overlay/compositor.py` | Real blur/dim/adaptive/secure masking of captured pixels |
| `veil/overlay/window.py` | Click-through overlay window and animation controller |
| `veil/overlay/win32.py` | Native window styles, capture exclusion, hotkey, DPI |
| `veil/ui/` | Tray icon, settings dialog, diagnostics window |
| `veil/app.py` | Application controller |
| `tests/` | Automated tests for masks, decisions, geometry, tracking, compositing |

## Testing

```bat
test.bat
```

85 automated tests cover mask generation (position, intensity, uncertainty,
proximity weighting, multi-observer union, shapes, coverage limits), decision
hysteresis and delays, head-pose/gaze geometry and the proximity model,
tracking/identity, the end-to-end pipeline, the compositor and settings.
Everything runs without a webcam or a display.

## Verified vs. unverified

Verified in this environment (1366x768, Intel UHD; the webcam streams but no
person was available in front of it):

- All 85 automated tests pass.
- The overlay window is layered, transparent, tool-window, no-activate,
  topmost; hit-testing at screen centre returns the desktop window, not Veil;
  the foreground window is never the overlay.
- WGC capture works with the overlay visible (no recursion) on this machine;
  the GDI fallback was also verified recursion-free (mean frame difference
  0.0 with the overlay visible vs. hidden).
- The full pipeline runs from a face image: face detected, primary calibrated,
  observer tracked, attention scored, protection activated, overlay visible
  with real composed pixels, and the mask region follows the observer's side.
- Webcam loss and recovery: the worker reports "Camera unavailable" while the
  source is gone and reconnects automatically when it returns.
- Emergency pause releases the webcam and screen capture, hides the overlay,
  and resumes both on the next press.
- Composition cost is ~25-40 ms at 640 px wide on the integrated GPU (blur /
  combined / secure); the overlay animates at up to 30 fps and is rate-limited
  when composition is expensive.

Not verified here (no person available to sit in front of the webcam, one
monitor):

- Live multi-person scenes, identity switching under real motion, and gaze
  accuracy with real faces.
- Absolute screen-region accuracy: gaze projection is approximate and falls
  back to conservative side-based masking when uncertain.
- Multi-monitor and high-DPI scaling beyond per-monitor DPI awareness.
- Physical webcam unplug/replug (simulated with a file source instead).

## Performance notes

- Vision runs on its own thread at 5-30 fps (default 15); rendering runs on a
  separate 30 Hz timer.
- The desktop is only captured while protection is actually visible; capture
  stops completely when no protection is required.
- Frames are processed at 640 px wide, not full resolution.
- No webcam footage, screen captures or face images are written to disk.

## Packaging

```bat
build_exe.bat
```

Produces `dist\Veil\Veil.exe` with PyInstaller (reproducible script; not run in
this environment).
