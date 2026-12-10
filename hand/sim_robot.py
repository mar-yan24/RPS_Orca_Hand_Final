"""The ORCA hand sim as a practice opponent, driven by the game's clock.

rock_paper_scissors.perform() blocks until the throw is done, so nothing else can run
while the hand moves. A practice round has to read the camera on every frame of the
countdown, so SimRobot works out where the hand should be at each moment instead, and the
caller advances it once per camera frame and gets a rendered image back.

Uses the same poses, wrist heights, and pose-to-sim conversion as rock_paper_scissors.py
and sim_poses.py. Needs mujoco and orca_sim, not orca_core.
"""

from __future__ import annotations

import pathlib
import sys

import mujoco
import numpy as np
from orca_sim import OrcaHandRight

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from rock_paper_scissors import COUNTDOWN_PUMPS, POSE_FOR_MOVE, POSES, WRIST_DOWN, WRIST_UP
from sim_poses import pose_to_ctrl

# Rendering a frame takes about 50 ms on a laptop, longer than a camera frame, so the sim is
# only redrawn while the hand is moving and for this long after it stops, to show it settle.
SETTLE_S = 0.2
# Most sim time stepped in one advance(). If the caller stalls, the sim jumps ahead instead
# of running hundreds of steps at once to catch up.
MAX_CATCH_UP_S = 0.1
# Camera angle around the hand in degrees. 200 shows the palm side, as a player would see it.
CAMERA_AZIMUTH = 200.0

Keyframes = list[tuple[float, np.ndarray]]


def countdown_keyframes(
    start: float,
    beat: float,
    current: np.ndarray,
    fist_up: np.ndarray,
    fist_down: np.ndarray,
    throw: np.ndarray,
) -> Keyframes:
    """(time, ctrl) keyframes for one round: a fist pump per countdown beat, then the throw.

    The hand starts from current at start. In each beat it raises the fist a quarter of the
    way in and lowers it at three quarters, so the last pump ends a quarter beat before
    "shoot", and the throw lands exactly on "shoot" at start + COUNTDOWN_PUMPS * beat.
    """
    keyframes = [(start, current)]
    for pump in range(COUNTDOWN_PUMPS):
        keyframes.append((start + (pump + 0.25) * beat, fist_up))
        keyframes.append((start + (pump + 0.75) * beat, fist_down))
    keyframes.append((start + COUNTDOWN_PUMPS * beat, throw))
    return keyframes


def ctrl_at(keyframes: Keyframes, t: float) -> np.ndarray:
    """Control targets at time t, moving in a straight line from one keyframe to the next.

    Before the first keyframe the hand holds the first one, and after the last it holds
    the last, so the throw stays up until the next round.
    """
    times = [time for time, _ in keyframes]
    if t <= times[0]:
        return keyframes[0][1]
    if t >= times[-1]:
        return keyframes[-1][1]
    # Index of the first keyframe after t, so t falls between keyframes i - 1 and i.
    i = int(np.searchsorted(times, t, side="right"))
    (t0, ctrl0), (t1, ctrl1) = keyframes[i - 1], keyframes[i]
    return ctrl0 + (ctrl1 - ctrl0) * (t - t0) / (t1 - t0)


class SimRobot:
    """The sim hand, stepped and rendered to match the wall clock."""

    def __init__(self, height: int = 360, width: int = 480) -> None:
        self.env = OrcaHandRight(version="v2", render_mode=None)
        self.env.reset(seed=0)
        self.model, self.data = self.env.unwrapped.model, self.env.unwrapped.data
        self.dt = self.model.opt.timestep * self.env.unwrapped.frame_skip
        self._renderer = mujoco.Renderer(self.model, height, width)
        # Same framing as sim_poses.py: the v2 scene has no named camera to use.
        self._camera = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(self.model, self._camera)
        self._camera.distance = self.model.stat.extent * 1.4
        self._camera.azimuth, self._camera.elevation = CAMERA_AZIMUTH, -15.0
        self._camera.lookat[2] = self.model.stat.center[2] * 1.4

        self._ctrl = self.data.ctrl.copy()
        self._keyframes: Keyframes = [(0.0, self._ctrl)]
        # Wall-clock time the sim has been stepped up to, set on the first advance().
        self._clock: float | None = None
        self._image: np.ndarray | None = None

    def _pose_ctrl(self, pose_name: str, wrist: float) -> np.ndarray:
        """Sim control targets for one of hand_poses.py's poses at the given wrist height."""
        return pose_to_ctrl(self.model, {**POSES[pose_name], "wrist": wrist}, warn=False)

    def start_round(self, start: float, beat: float, move: str) -> None:
        """Pump on each beat from start, then throw move ("rock", "paper" or "scissors")."""
        self._keyframes = countdown_keyframes(
            start,
            beat,
            current=self._ctrl,
            fist_up=self._pose_ctrl("fist", WRIST_UP),
            fist_down=self._pose_ctrl("fist", WRIST_DOWN),
            throw=self._pose_ctrl(POSE_FOR_MOVE[move], WRIST_DOWN),
        )

    def advance(self, now: float) -> np.ndarray:
        """Step the sim up to time now and return its RGB image."""
        if self._clock is None:
            self._clock = now
        self._clock = max(self._clock, now - MAX_CATCH_UP_S)
        while self._clock + self.dt <= now:
            self._clock += self.dt
            self._ctrl = ctrl_at(self._keyframes, self._clock)
            self.env.step(self._ctrl.astype(np.float32))

        still_moving = now <= self._keyframes[-1][0] + SETTLE_S
        if self._image is None or still_moving:
            self._renderer.update_scene(self.data, camera=self._camera)
            self._image = self._renderer.render()
        return self._image

    def close(self) -> None:
        self._renderer.close()
        self.env.close()
