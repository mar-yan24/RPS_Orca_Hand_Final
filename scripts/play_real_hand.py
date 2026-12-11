"""Play rock, paper, scissors against the physical ORCA hand, read by the camera.

Same game as scripts/try_throw.py --robot sim, but the robot's throw is made by the real
hand through hand/safe_rps.py's MonitoredHand, which watches every motor's current and
cuts torque if anything strains. try_throw.py is left as it is for the sim.

The hand moves in a background thread so the camera keeps reading during the countdown:
it pumps the fist once per countdown beat and lands its throw on "SHOOT!". Press space to
start a round and q or Esc to quit; the hand opens and turns torque off on the way out.

On a Mac the RealSense needs sudo (see docs/camera.md):
    sudo env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 $PY scripts/play_real_hand.py --depth-range 0.3 0.65
    PYTHONPATH=src $PY scripts/play_real_hand.py --mock --webcam    # no hand hardware
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
import threading
import time
from pathlib import Path

import cv2

SCRIPTS_DIR = Path(__file__).resolve().parent
HAND_DIR = SCRIPTS_DIR.parent / "hand"
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(HAND_DIR))

import try_throw  # noqa: E402
from rock_paper_scissors import COUNTDOWN_PUMPS, POSE_FOR_MOVE, WRIST_DOWN, WRIST_UP, _with_wrist  # noqa: E402
from safe_rps import DEFAULT_CALIBRATION, DEFAULT_CONFIG, Limits, MonitoredHand, SafetyAbort  # noqa: E402
from hand_poses import POSES, THUMB_OUT  # noqa: E402

from rps_vision.camera.base import CameraError  # noqa: E402
from rps_vision.gesture.recognizer import GestureRecognizer, Move  # noqa: E402
from rps_vision.gesture.throw import read_throw  # noqa: E402

logger = logging.getLogger("play_real_hand")
WHITE, RED, YELLOW = try_throw.WHITE, try_throw.RED, try_throw.YELLOW


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--webcam", type=int, nargs="?", const=0, metavar="INDEX")
    parser.add_argument("--landmarker", type=Path, default=try_throw.DEFAULT_LANDMARKER_PATH)
    parser.add_argument("--classifier", type=Path, default=try_throw.DEFAULT_CLASSIFIER_PATH)
    parser.add_argument("--min-score", type=float, default=try_throw.DEFAULT_MIN_SCORE)
    parser.add_argument("--depth-range", type=float, nargs=2, metavar=("NEAR_M", "FAR_M"),
                        help="ignore everything outside this band in meters (RealSense only)")
    parser.add_argument("--beat", type=float, default=1.0, help="seconds per countdown number")
    parser.add_argument("--window", type=float, default=try_throw.DEFAULT_WINDOW_S,
                        help="seconds to read after SHOOT")
    parser.add_argument("--stable-frames", type=int, default=try_throw.DEFAULT_STABLE_FRAMES,
                        help="frames in a row a move must hold to count")
    parser.add_argument("--throw-s", type=float, default=0.35,
                        help="seconds the hand takes to form its throw; it starts this long before SHOOT")
    parser.add_argument("--thumb-delay", type=float, default=0.25,
                        help="scissors only: seconds after SHOOT before the thumb tucks back in")
    parser.add_argument("--mock", action="store_true", help="orca_core's simulated hand, no hardware")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--cap", type=float, default=300.0, help="goal-current limit per finger motor, mA")
    args = parser.parse_args()
    if args.depth_range is not None:
        try:
            args.depth_range = try_throw.DepthRange(*args.depth_range)
        except ValueError as exc:
            parser.error(str(exc))
    # Each beat holds one pump: up then down, each half a beat including the settle.
    if args.beat < 0.6:
        parser.error("--beat must be at least 0.6 s so the hand can pump in time")
    return args


class RealHandRobot:
    """The physical hand as the opponent, moved in a background thread on the game's clock."""

    SETTLE_S = 0.05
    # Each go() spends about this long beyond its move reading the motors, so the throw starts
    # this much earlier to land on SHOOT (measured 0.15 to 0.2 s).
    LEAD_S = 0.15

    def __init__(self, args: argparse.Namespace) -> None:
        self.beat, self.throw_s, self.thumb_delay = args.beat, args.throw_s, args.thumb_delay
        self.hand = MonitoredHand(args.config, Limits(current_cap_ma=args.cap), move_s=args.throw_s,
                                  settle_s=self.SETTLE_S, mock=args.mock, log_dir=HAND_DIR / "runs",
                                  calibration=args.calibration)
        self._thread: threading.Thread | None = None
        self.error: str | None = None

    def start(self) -> None:
        self.hand.start()

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def stopped(self) -> str | None:
        """Why the hand stopped, or None while it can still play."""
        return self.hand.tripped or self.error

    def start_round(self, start: float, move: Move) -> None:
        self._thread = threading.Thread(target=self._play, args=(start, move), daemon=True)
        self._thread.start()

    def _play(self, start: float, move: Move) -> None:
        shoot = start + COUNTDOWN_PUMPS * self.beat
        # Each go() runs its move then a short settle, so give each half-pump a bit under half a beat.
        half = max(0.2, self.beat / 2 - self.SETTLE_S - 0.05)
        try:
            for pump in range(COUNTDOWN_PUMPS):
                self._wait_until(start + pump * self.beat)
                # The last pump is shortened so the throw can start throw_s before SHOOT.
                if pump == COUNTDOWN_PUMPS - 1:
                    room = shoot - self.throw_s - self.LEAD_S - time.monotonic()
                    half = max(0.15, room / 2 - self.SETTLE_S - 0.03)
                self.hand.go(_with_wrist("fist", WRIST_UP), seconds=half, label="fist")
                self.hand.go(_with_wrist("fist", WRIST_DOWN), seconds=half, label="fist")
            self._wait_until(shoot - self.throw_s - self.LEAD_S)
            pose = POSE_FOR_MOVE[move.value]
            if pose == "peace":
                self._throw_scissors()
            else:
                self.hand.go(_with_wrist(pose, WRIST_DOWN), seconds=self.throw_s, label=pose)
        except SafetyAbort as exc:
            self.error = str(exc)
            self.hand.emergency_stop(self.error)
        except Exception as exc:
            self.error = f"unexpected error: {exc}"
            self.hand.emergency_stop(self.error)

    def _throw_scissors(self) -> None:
        """Scissors in two steps, so the thumb doesn't block the index on its way up.

        The fist and peace poses both tuck the thumb over the index, so going straight from one
        to the other drives the index into the thumb. Instead the thumb swings out while the
        index and middle extend (this V lands on SHOOT), then tucks over ring and pinky.
        """
        peace = _with_wrist("peace", WRIST_DOWN)
        self.hand.go({**peace, **THUMB_OUT}, seconds=self.throw_s, label="peace-thumb-out")
        time.sleep(self.thumb_delay)
        self.hand.go(peace, seconds=self.throw_s, label="peace")

    @staticmethod
    def _wait_until(t: float) -> None:
        delay = t - time.monotonic()
        if delay > 0:
            time.sleep(delay)

    def close(self) -> None:
        if self._thread is not None:
            self._thread.join(timeout=10.0)
        if self.hand.energized and not self.hand.stopped:
            try:
                self.hand.go(POSES["open"], seconds=1.5, label="open")
            except SafetyAbort as exc:
                self.hand.emergency_stop(str(exc))
        if self.hand.energized:
            self.hand.summary()
        self.hand.close()


def play_round(source, recognizer: GestureRecognizer, robot: RealHandRobot, args):
    start = time.monotonic()
    shoot_time = start + len(try_throw.COUNTDOWN) * args.beat
    # The robot picks uniformly at random and never looks at the player's move.
    robot_move = random.choice(list(Move))
    robot.start_round(start, robot_move)

    def on_frame(frame, gesture) -> None:
        text = try_throw.countdown_text(frame.timestamp, shoot_time, args.beat)
        color = YELLOW if text == "SHOOT!" else WHITE
        try_throw.show(try_throw.render(frame, recognizer, gesture, text, color))

    result = read_throw(source, recognizer, shoot_time, window_s=args.window,
                        stable_frames=args.stable_frames, on_frame=on_frame)
    return result, robot_move


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args()
    try:
        recognizer = GestureRecognizer(args.landmarker, args.classifier,
                                       min_score=args.min_score, depth_range=args.depth_range)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1

    robot = RealHandRobot(args)
    try:
        robot.start()
    except SafetyAbort as exc:
        if robot.hand.energized:
            robot.hand.emergency_stop(str(exc))
        else:
            logger.error("Refusing to start the hand: %s", exc)
        robot.hand.close()
        return 3
    except Exception as exc:
        logger.error("Could not start the hand: %s. Check the 12 V supply and USB-C data cable.", exc)
        robot.hand.close()
        return 2

    banner, color, banner_until = "SPACE to play", WHITE, 0.0
    try:
        with recognizer, try_throw.open_source(args) as source:
            while True:
                frame = source.read(timeout_s=2.0)
                gesture = recognizer.recognize(frame)
                if robot.stopped:
                    banner, color = "HAND STOPPED (torque off) - q to quit", RED
                elif time.monotonic() > banner_until:
                    banner, color = "SPACE to play", WHITE
                key = try_throw.show(try_throw.render(frame, recognizer, gesture, banner, color))
                if key in (ord("q"), 27):
                    break
                if key != ord(" ") or robot.busy or robot.stopped:
                    continue

                result, robot_move = play_round(source, recognizer, robot, args)
                logger.info("%s | %s | %d of %d frames had a hand | robot threw %s",
                            result.reason, result.history_text(), result.hand_frames,
                            len(result.history), robot_move.name)
                if robot.stopped:
                    banner, color = f"HAND STOPPED: {robot.stopped}", RED
                else:
                    banner, color = try_throw.result_banner(result, robot_move)
                banner_until = time.monotonic() + try_throw.RESULT_HOLD_S
    except CameraError as exc:
        logger.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        print()
    finally:
        cv2.destroyAllWindows()
        robot.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
