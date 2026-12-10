import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("orca_sim")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "hand"))
sys.path.insert(0, str(REPO / "scripts"))

from sim_robot import SETTLE_S, SimRobot, countdown_keyframes, ctrl_at  # noqa: E402
from try_throw import outcome  # noqa: E402

from rps_vision.gesture.recognizer import Move  # noqa: E402

CURRENT, UP, DOWN, THROW = (np.full(2, value) for value in (0.0, 1.0, 2.0, 3.0))


def test_countdown_pumps_on_each_beat_and_throws_on_shoot():
    keyframes = countdown_keyframes(10.0, 1.0, CURRENT, UP, DOWN, THROW)
    times = [time for time, _ in keyframes]
    assert times == [10.0, 10.25, 10.75, 11.25, 11.75, 12.25, 12.75, 13.0]
    assert [ctrl[0] for _, ctrl in keyframes] == [0, 1, 2, 1, 2, 1, 2, 3]


def test_ctrl_at_moves_linearly_between_keyframes_and_holds_at_the_ends():
    keyframes = [(0.0, CURRENT), (1.0, UP), (2.0, THROW)]
    np.testing.assert_allclose(ctrl_at(keyframes, -5.0), CURRENT)
    np.testing.assert_allclose(ctrl_at(keyframes, 0.25), np.full(2, 0.25))
    np.testing.assert_allclose(ctrl_at(keyframes, 1.0), UP)
    np.testing.assert_allclose(ctrl_at(keyframes, 1.5), np.full(2, 2.0))
    np.testing.assert_allclose(ctrl_at(keyframes, 99.0), THROW)


@pytest.mark.parametrize(
    ("player", "robot", "result"),
    [
        (Move.ROCK, Move.SCISSORS, "YOU WIN"),
        (Move.PAPER, Move.ROCK, "YOU WIN"),
        (Move.SCISSORS, Move.PAPER, "YOU WIN"),
        (Move.ROCK, Move.PAPER, "ROBOT WINS"),
        (Move.PAPER, Move.PAPER, "DRAW"),
        (None, Move.ROCK, "NO THROW, ROBOT WINS"),
    ],
)
def test_outcome(player, robot, result):
    assert outcome(player, robot) == result


def test_sim_robot_lands_the_throw_on_shoot_and_stops_redrawing_once_still():
    robot = SimRobot(height=120, width=160)
    try:
        start, beat = 100.0, 0.2
        robot.advance(start)
        robot.start_round(start, beat, "paper")
        shoot = start + 3 * beat
        # Step through the round in camera-sized increments.
        for now in np.arange(start, shoot + 0.5, 1 / 30):
            image = robot.advance(float(now))
        assert image.shape == (120, 160, 3)
        np.testing.assert_allclose(robot._ctrl, robot._pose_ctrl("open", 0.3))

        # Long after the hand stopped, the last image is reused instead of redrawn.
        still = robot.advance(shoot + SETTLE_S + 1.0)
        assert robot.advance(shoot + SETTLE_S + 1.1) is still
    finally:
        robot.close()
