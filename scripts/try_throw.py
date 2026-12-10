"""Practice rounds: count down "3, 2, 1, SHOOT!" on the camera feed and read the throw.

Between rounds the window shows live recognition of whatever hand is in view. Press space
to start a round and q or Esc to quit. Uses the RealSense by default, with its depth image
beside the color image and the depth crop outlined in orange. Pass --webcam to use a
laptop camera instead.

With --robot sim, the ORCA hand sim plays against you in a panel on the right: it pumps
its fist through the countdown, lands a random throw on "shoot", and the banner shows
who won. The winner logic here is only for practice; the real game's lives with Mark.

After each round the terminal prints the frame-by-frame history of the window after
"shoot", e.g. "RRR..PPPPPPPPPPPPPPP": R, P and S are confident moves, and . is a frame
with no confident move. Use it to tune --window and --stable-frames.
"""

from __future__ import annotations

import argparse
import logging
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from rps_vision.camera.base import CameraError, FrameSource
from rps_vision.camera.depth import DepthRange
from rps_vision.camera.webcam import WebcamSource
from rps_vision.gesture.overlay import draw_gesture, draw_region, with_banner, with_depth_panel
from rps_vision.gesture.recognizer import (
    DEFAULT_CLASSIFIER_PATH,
    DEFAULT_LANDMARKER_PATH,
    DEFAULT_MIN_SCORE,
    GestureRecognizer,
    HandGesture,
    Move,
)
from rps_vision.gesture.throw import (
    DEFAULT_STABLE_FRAMES,
    DEFAULT_WINDOW_S,
    ThrowResult,
    read_throw,
)
from rps_vision.types import Frame

logger = logging.getLogger("try_throw")

HAND_DIR = Path(__file__).resolve().parents[1] / "hand"
WINDOW_NAME = "RPS throw"
COUNTDOWN = ("3", "2", "1")
# Seconds the result stays on screen after a round.
RESULT_HOLD_S = 3.0
WHITE, GREEN, RED, YELLOW = (255, 255, 255), (0, 220, 0), (0, 0, 230), (0, 220, 255)
# The move each move beats.
BEATS = {Move.ROCK: Move.SCISSORS, Move.PAPER: Move.ROCK, Move.SCISSORS: Move.PAPER}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--webcam", type=int, nargs="?", const=0, metavar="INDEX")
    parser.add_argument("--landmarker", type=Path, default=DEFAULT_LANDMARKER_PATH)
    parser.add_argument("--classifier", type=Path, default=DEFAULT_CLASSIFIER_PATH)
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    parser.add_argument(
        "--depth-range",
        type=float,
        nargs=2,
        metavar=("NEAR_M", "FAR_M"),
        help="ignore everything outside this band in meters (RealSense only)",
    )
    parser.add_argument("--beat", type=float, default=1.0, help="seconds per countdown number")
    parser.add_argument(
        "--window", type=float, default=DEFAULT_WINDOW_S, help="seconds to read after SHOOT"
    )
    parser.add_argument(
        "--stable-frames",
        type=int,
        default=DEFAULT_STABLE_FRAMES,
        help="frames in a row a move must hold to count",
    )
    parser.add_argument(
        "--robot", choices=("none", "sim"), default="none", help="play against the hand sim"
    )
    args = parser.parse_args()
    if args.depth_range is not None:
        try:
            args.depth_range = DepthRange(*args.depth_range)
        except ValueError as exc:
            parser.error(str(exc))
    return args


def open_source(args: argparse.Namespace) -> FrameSource:
    if args.webcam is not None:
        return WebcamSource(args.webcam)
    from rps_vision.camera.realsense import RealSenseSource

    return RealSenseSource()


def open_robot(args: argparse.Namespace):
    """The hand sim, or None without --robot sim."""
    if args.robot != "sim":
        return None
    # hand/ is Ruchi's folder of scripts, not an installed package, so it is imported by path.
    sys.path.insert(0, str(HAND_DIR))
    from sim_robot import SimRobot

    return SimRobot()


def countdown_text(now: float, shoot_time: float, beat: float) -> str:
    """The countdown number to show at time now, or SHOOT! once shoot_time has passed."""
    if now >= shoot_time:
        return "SHOOT!"
    beats_left = math.ceil((shoot_time - now) / beat)
    # A frame captured just before the round started can be more than three beats before
    # shoot_time, so clamp to the first number instead of indexing past it.
    return COUNTDOWN[max(0, len(COUNTDOWN) - beats_left)]


def outcome(player: Move | None, robot: Move) -> str:
    """Round result from the player's side. An invalid throw loses."""
    if player is None:
        return "NO THROW, ROBOT WINS"
    if player is robot:
        return "DRAW"
    return "YOU WIN" if BEATS[player] is robot else "ROBOT WINS"


def render(
    frame: Frame,
    recognizer: GestureRecognizer,
    gesture: HandGesture | None,
    banner: str,
    color: tuple[int, int, int],
    robot_rgb: np.ndarray | None = None,
) -> np.ndarray:
    """Camera view with the hand drawn, then depth and the robot beside it, banner on top."""
    bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
    if recognizer.last_region is not None:
        draw_region(bgr, recognizer.last_region)
    if gesture is not None:
        draw_gesture(bgr, gesture)
    view = with_depth_panel(bgr, frame, recognizer.last_region)
    if robot_rgb is not None:
        # Scale the sim image to the camera's height so the panels line up side by side.
        height = view.shape[0]
        width = round(robot_rgb.shape[1] * height / robot_rgb.shape[0])
        robot_bgr = cv2.cvtColor(cv2.resize(robot_rgb, (width, height)), cv2.COLOR_RGB2BGR)
        view = np.hstack([view, robot_bgr])
    return with_banner(view, banner, color)


def show(image: np.ndarray) -> int:
    """Show image and return the code of the key pressed, or 255 when none was."""
    cv2.imshow(WINDOW_NAME, image)
    # waitKey also gives OpenCV the moment it needs to repaint the window.
    return cv2.waitKey(1) & 0xFF


def play_round(
    source: FrameSource, recognizer: GestureRecognizer, robot, args: argparse.Namespace
) -> tuple[ThrowResult, Move | None]:
    """Count down, read the throw, and return it with the robot's move (None without one)."""
    start = time.monotonic()
    shoot_time = start + len(COUNTDOWN) * args.beat
    robot_move = None
    if robot is not None:
        # The robot picks uniformly at random and never looks at the player's move.
        robot_move = random.choice(list(Move))
        robot.start_round(start, args.beat, robot_move.value)

    def on_frame(frame: Frame, gesture: HandGesture | None) -> None:
        text = countdown_text(frame.timestamp, shoot_time, args.beat)
        robot_rgb = None if robot is None else robot.advance(time.monotonic())
        color = YELLOW if text == "SHOOT!" else WHITE
        show(render(frame, recognizer, gesture, text, color, robot_rgb))

    result = read_throw(
        source,
        recognizer,
        shoot_time,
        window_s=args.window,
        stable_frames=args.stable_frames,
        on_frame=on_frame,
    )
    return result, robot_move


def result_banner(result: ThrowResult, robot_move: Move | None) -> tuple[str, tuple[int, int, int]]:
    """Banner text and color for the end of a round."""
    if robot_move is None:
        if result.move is None:
            return "NO THROW", RED
        return result.move.name, GREEN
    player = "?" if result.move is None else result.move.name
    verdict = outcome(result.move, robot_move)
    color = GREEN if verdict == "YOU WIN" else WHITE if verdict == "DRAW" else RED
    return f"YOU {player} vs ROBOT {robot_move.name}: {verdict}", color


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args()
    try:
        recognizer = GestureRecognizer(
            args.landmarker,
            args.classifier,
            min_score=args.min_score,
            depth_range=args.depth_range,
        )
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1

    robot = open_robot(args)
    banner, color, banner_until = "SPACE to play", WHITE, 0.0
    try:
        with recognizer, open_source(args) as source:
            while True:
                frame = source.read(timeout_s=2.0)
                gesture = recognizer.recognize(frame)
                # After a round, the result stays in the banner for RESULT_HOLD_S.
                if time.monotonic() > banner_until:
                    banner, color = "SPACE to play", WHITE
                robot_rgb = None if robot is None else robot.advance(time.monotonic())
                key = show(render(frame, recognizer, gesture, banner, color, robot_rgb))
                if key in (ord("q"), 27):
                    break
                if key != ord(" "):
                    continue

                result, robot_move = play_round(source, recognizer, robot, args)
                logger.info(
                    "%s | %s | %d of %d frames had a hand%s",
                    result.reason,
                    result.history_text(),
                    result.hand_frames,
                    len(result.history),
                    "" if robot_move is None else f" | robot threw {robot_move.name}",
                )
                banner, color = result_banner(result, robot_move)
                banner_until = time.monotonic() + RESULT_HOLD_S
    except CameraError as exc:
        logger.error("%s", exc)
        return 1
    finally:
        cv2.destroyAllWindows()
        if robot is not None:
            robot.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
