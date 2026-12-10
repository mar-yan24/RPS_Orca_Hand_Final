# Gesture recognition

Reads the player's rock, paper, or scissors from the camera. Set up first with [setup.md](setup.md).

## How it works

1. **Depth crop** (optional): keep only the largest blob inside the depth band, the player's hand.
2. **MediaPipe Hand Landmarker**: finds 21 points on the hand.
3. **Our classifier**: reads the points as `rock`, `paper`, `scissors`, or `none`. A move counts only above 0.70.
4. **Throw window**: after "shoot", the throw is the last move held for 3 frames in a row within 1 second.

## Use it

```python
import time

from rps_vision.camera import DepthRange
from rps_vision.camera.realsense import RealSenseSource
from rps_vision.gesture import GestureRecognizer, Move, read_throw

with GestureRecognizer(depth_range=DepthRange(0.3, 0.65)) as recognizer, RealSenseSource() as camera:
    # time.monotonic() time of "shoot". Frames before it are skipped.
    shoot_time = time.monotonic() + 3.0
    result = read_throw(camera, recognizer, shoot_time)

# Move.ROCK, Move.PAPER, Move.SCISSORS, or None for an invalid throw
print(result.move, result.reason)
```

- `read_throw` returns 1 second after "shoot".
- Make the recognizer once and reuse it. Loading takes a few seconds.
- For Ruchi's `perform()`: `{Move.ROCK: 1, Move.PAPER: 2, Move.SCISSORS: 3}`.

`result` also has `history_text()`, the window frame by frame, like `RRR..PPPPPP` (`.` is no confident move).

## Practice

Counts down "3, 2, 1, SHOOT!" and reads your throw. Space to play, q to quit.

```sh
PYTHONPATH=src $PY scripts/try_throw.py --webcam
sudo env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 $PY scripts/try_throw.py --depth-range 0.3 0.65
```

| Flag | Default | |
|---|---|---|
| `--robot sim` | off | Play against the hand sim |
| `--depth-range NEAR FAR` | off | Depth crop, in meters |
| `--window` | 1.0 | Seconds to read after "shoot" |
| `--beat` | 1.0 | Seconds per countdown number |
| `--min-score` | 0.70 | Score a move must beat |

## Retrain the classifier

```sh
PYTHONPATH=src $PY scripts/train_gesture_classifier.py
PYTHONPATH=src $PY scripts/train_gesture_classifier.py --data data/gestures/my_photos
```

The first uses Google's photos from [setup.md](setup.md). For your own, make one folder per label: `rock/`, `paper/`, `scissors/`, `none/`. It prints the accuracy and saves to `models/rps_classifier.joblib`.

## Limits

- One player in the depth band. A second person at the same distance can steal the crop.
- Palm-down paper and scissors pointed at the camera are rarely read well.
