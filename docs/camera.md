# Camera (RealSense D435i)

Capture and depth filtering for the RPS ORCA hand.

## Use it

```python
import mediapipe as mp

from rps_vision.camera import DepthRange, apply_depth_mask
from rps_vision.camera.realsense import RealSenseSource

with RealSenseSource() as camera:
    frame = camera.read()
    rgb = frame.rgb  # unfiltered, the default input
    masked = apply_depth_mask(frame, DepthRange(0.3, 0.65))  # optional, background blacked out
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
```

Run from the repo root with `PYTHONPATH=src` until the project is packaged.

## What a frame holds

| Field | Contents |
|---|---|
| `rgb` | H×W×3 uint8 in RGB order, ready for MediaPipe |
| `depth` | H×W uint16 aligned to `rgb`, 0 means no reading, `None` if the frame had no depth |
| `depth_scale` | Meters per depth unit, about 0.001 |
| `timestamp` | `time.monotonic()` seconds when the computer received the frame |
| `capture_ms` | Camera capture time in milliseconds, on the `global_time` clock that tracks the computer's clock |

## Depth filter

`DepthRange(0.3, 0.65)` kept a fist held about 50 cm from the camera and blacked out the player behind it. Anything else in that band, like objects on the table in front of the camera, also stays visible, so keep that area clear.

## Without the camera

Gesture work doesn't need the camera or `pyrealsense2`. Install `numpy opencv-contrib-python mediapipe` and run with `PYTHONPATH=src`. These are real D435i frames, cropped around the hand:

| `frame.rgb` | With `DepthRange(0.3, 0.65)` |
|---|---|
| ![Unfiltered frame of a fist](images/fist-color.png) | ![Same frame with the background blacked out](images/fist-masked.png) |

Load one with `mp.Image.create_from_file("docs/images/fist-color.png")`.

## On a Mac

- The program that opens the camera needs `sudo`.
- Only one program can use the camera, so quit Photo Booth, Zoom, and `realsense-viewer` first.
- `pyrealsense2-macosx` 2.56.5 crashes with the D435i. Use pyrealsense2 2.59.2 built from Intel's source. Tisya has the wheel, and it also needs `brew install libusb`.

## Check the camera

```sh
sudo env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 <venv>/bin/python scripts/check_camera.py --depth-range 0.3 0.65
```

Expect about 30 fps, no dropped frames, and the `global_time` clock. Previews are saved to `data/camera_check/`.

## Dependencies

Python 3.11+, `numpy`, `opencv-contrib-python` (MediaPipe needs this one, so don't add `opencv-python` too), and `pyrealsense2` (2.59 from PyPI on Linux and Windows, the local 2.59.2 wheel on a Mac).
