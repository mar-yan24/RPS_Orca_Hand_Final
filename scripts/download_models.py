"""Download MediaPipe's Hand Landmarker model into models/.

The rock, paper, scissors classifier is not downloaded: train it with
scripts/train_gesture_classifier.py.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

from rps_vision.gesture.recognizer import DEFAULT_LANDMARKER_PATH, LANDMARKER_URL


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_LANDMARKER_PATH)
    parser.add_argument("--force", action="store_true", help="download even if the file exists")
    args = parser.parse_args()

    if args.output.is_file() and not args.force:
        print(f"Model already at {args.output}, pass --force to download again")
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Download to a temporary name so an interrupted download never looks like a model.
    partial = args.output.with_suffix(".part")
    print(f"Downloading {LANDMARKER_URL}")
    urllib.request.urlretrieve(LANDMARKER_URL, partial)
    partial.replace(args.output)
    print(f"Saved {args.output.stat().st_size / 1e6:.1f} MB to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
