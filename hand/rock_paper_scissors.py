"""Rock-paper-scissors on the ORCA hand: 1 = rock, 2 = paper, 3 = scissors.

The hand pumps its fist three times ("rock, paper, scissors...") and then
throws the chosen move. Works on the MuJoCo sim or the physical hand.

Typing a number is the stand-in for the CV team's object detection. When that
lands, it calls the same function the prompt below calls:

    from rock_paper_scissors import make_hand, perform
    hand = make_hand("sim")          # or "real" / "mock"
    perform(hand, 2)                 # 1 rock, 2 paper, 3 scissors
    hand.close()

Run it:
    # sim, from this repo's root in an env with mujoco + orca_sim (macOS needs mjpython for the viewer)
    mjpython hand/rock_paper_scissors.py
    mjpython hand/rock_paper_scissors.py --move 3      # one throw, then exit

    # physical hand (or orca_core's mock), from ../orca_core
    VIRTUAL_ENV= uv run python ../RPS_Orca_Hand_Final/hand/rock_paper_scissors.py --backend real
    VIRTUAL_ENV= uv run python ../RPS_Orca_Hand_Final/hand/rock_paper_scissors.py --backend mock

Pose data comes from hand/hand_poses.py, so the sim and the hand throw the
same shapes.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from hand_poses import POSES

MOVES = {1: "rock", 2: "paper", 3: "scissors"}
POSE_FOR_MOVE = {"rock": "fist", "paper": "open", "scissors": "peace"}

# Our hand's config: orcahand-right with thumb_mcp's motor negated (the thumb PP
# is reversed on our build). The fix lives there, so poses need no flipping.
HAND_CONFIG = str(pathlib.Path(__file__).parent / "config" / "config.yaml")

# Joints to flip in code on the physical hand. Empty: hand/config/config.yaml
# already handles the thumb PP; adding thumb_mcp here would reverse it twice.
PHYSICAL_REVERSED: tuple[str, ...] = ()

COUNTDOWN_PUMPS = 3
WRIST_UP, WRIST_DOWN = 0.55, 0.3  # fractions of wrist ROM for the countdown pumps


def _with_wrist(pose_name: str, wrist: float) -> dict[str, float]:
    return {**POSES[pose_name], "wrist": wrist}


class SimHand:
    """The MuJoCo sim (orca_sim). Needs mujoco + orca_sim, not orca_core."""

    def __init__(self, view: bool = True, move_s: float = 0.35) -> None:
        import numpy as np
        from orca_sim import OrcaHandRight
        from sim_poses import pose_to_ctrl

        self._np, self._pose_to_ctrl = np, pose_to_ctrl
        self.env = OrcaHandRight(version="v2", render_mode="human" if view else None)
        self.env.reset(seed=0)
        m = self.env.unwrapped.model
        self.model, self.data = m, self.env.unwrapped.data
        self.dt = m.opt.timestep * self.env.unwrapped.frame_skip
        self.move_s, self.view = move_s, view
        self._ctrl = self.data.ctrl.copy()

    def go(self, pose: dict[str, float], seconds: float | None = None) -> None:
        target = self._pose_to_ctrl(self.model, pose, warn=False)
        n = max(1, round((seconds or self.move_s) / self.dt))
        for k in range(1, n + 1):
            start = time.perf_counter()
            self.env.step((self._ctrl + (target - self._ctrl) * k / n).astype(self._np.float32))
            if self.view:
                time.sleep(max(0.0, self.dt - (time.perf_counter() - start)))
        self._ctrl = target

    def close(self) -> None:
        self.env.close()


class OrcaCoreHand:
    """The physical hand, or orca_core's mock. Runs in orca_core's venv."""

    def __init__(self, mock: bool = False, config_path: str | None = None) -> None:
        from orca_core.utils.cli import connect_hand, create_hand

        self.hand = create_hand(config_path, use_mock=mock)
        connect_hand(self.hand)
        if not mock and not self.hand.is_calibrated(verbose=True):
            self.close()
            raise RuntimeError(
                "Hand is not calibrated. Run orca_core's scripts/calibrate.py first."
            )
        self.hand.init_joints()  # torque on, current limit, move to neutral
        self.mock = mock

    def go(self, pose: dict[str, float], seconds: float | None = None) -> None:
        pose = dict(pose)
        if not self.mock:
            for joint in PHYSICAL_REVERSED:
                pose[joint] = 1.0 - pose[joint]
        steps = max(2, round((seconds or 0.35) / 0.02))
        self.hand.set_joint_positions(
            self.hand.pose_from_fractions(pose), num_steps=steps, step_size=0.02
        )

    def close(self) -> None:
        from orca_core.utils.cli import shutdown_hand

        shutdown_hand(self.hand)


def make_hand(backend: str = "sim", **kwargs) -> SimHand | OrcaCoreHand:
    """``backend``: "sim" (MuJoCo), "real" (physical hand) or "mock" (orca_core mock)."""
    if backend == "sim":
        return SimHand(**kwargs)
    if backend in ("real", "mock"):
        return OrcaCoreHand(mock=backend == "mock", **kwargs)
    raise ValueError(f"unknown backend {backend!r}: use sim, real or mock")


def perform(hand: SimHand | OrcaCoreHand, move: int, countdown: bool = True) -> str:
    """Pump the fist (optional), then throw ``move`` (1 rock, 2 paper, 3 scissors).

    Returns the move's name. The hand holds the throw until the next call.
    """
    if move not in MOVES:
        raise ValueError(f"move must be 1 (rock), 2 (paper) or 3 (scissors), got {move!r}")
    name = MOVES[move]
    if countdown:
        for _ in range(COUNTDOWN_PUMPS):
            hand.go(_with_wrist("fist", WRIST_UP))
            hand.go(_with_wrist("fist", WRIST_DOWN))
    hand.go(_with_wrist(POSE_FOR_MOVE[name], WRIST_DOWN))
    return name


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", choices=("sim", "real", "mock"), default="sim")
    ap.add_argument(
        "--config",
        default=HAND_CONFIG,
        help="orca_core config.yaml (real/mock); default: hand/config/config.yaml.",
    )
    ap.add_argument("--move", type=int, choices=sorted(MOVES), help="Throw once and exit.")
    ap.add_argument("--no-countdown", action="store_true", help="Skip the three fist pumps.")
    ap.add_argument("--no-view", action="store_true", help="Sim without the viewer window.")
    args = ap.parse_args()

    if args.backend == "sim":
        hand = make_hand("sim", view=not args.no_view)
    else:
        hand = make_hand(args.backend, config_path=args.config)

    try:
        if args.move:
            print(perform(hand, args.move, countdown=not args.no_countdown))
            time.sleep(1.5)
            return 0
        while True:
            raw = input("1 = rock, 2 = paper, 3 = scissors, q = quit: ").strip().lower()
            if raw in ("q", "quit", "exit"):
                return 0
            if raw not in ("1", "2", "3"):
                print("  type 1, 2 or 3")
                continue
            print(f"  -> {perform(hand, int(raw), countdown=not args.no_countdown)}")
    except (KeyboardInterrupt, EOFError):
        print()
        return 0
    finally:
        hand.go(POSES["open"])  # end relaxed, not clenched
        hand.close()


if __name__ == "__main__":
    raise SystemExit(main())
