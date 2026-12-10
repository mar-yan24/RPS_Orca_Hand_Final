import numpy as np
import pytest

pytest.importorskip("mediapipe")

from rps_vision.camera.base import FrameSource  # noqa: E402
from rps_vision.gesture.overlay import with_banner, with_depth_panel  # noqa: E402
from rps_vision.gesture.recognizer import BoundingBox, HandGesture, Move  # noqa: E402
from rps_vision.gesture.throw import decide_throw, read_throw, settled_move  # noqa: E402
from rps_vision.types import Frame  # noqa: E402

R, P, S = Move.ROCK, Move.PAPER, Move.SCISSORS
BOX = BoundingBox(0, 0, 1, 1)


def hand(move: Move | None, label: str | None = None) -> HandGesture:
    """A recognized hand with the given move, or an unconfident hand when move is None."""
    return HandGesture(
        label=label or (move.value if move else "none"),
        score=0.9 if move else 0.5,
        move=move,
        bbox=BOX,
        landmarks=np.zeros((21, 2), dtype=np.float32),
    )


def test_settled_move_takes_the_last_steady_run():
    # The countdown fist, a blurry frame, then the paper opens and holds.
    assert settled_move([R, R, R, None, P, P, P, P], stable_frames=3) == (P, 7)


def test_settled_move_ignores_runs_that_are_too_short():
    assert settled_move([R, R, R, P, P, S], stable_frames=3) == (R, 2)
    assert settled_move([R, P, R, P, None], stable_frames=2) == (None, -1)


def test_settled_move_is_broken_by_frames_without_a_move():
    assert settled_move([S, S, None, S, S], stable_frames=3) == (None, -1)


def test_decide_throw_returns_the_last_frame_of_the_deciding_run():
    gestures = [hand(R), hand(R), hand(R), hand(P), hand(P), hand(P), None]
    result = decide_throw(gestures, stable_frames=3)
    assert result.move is P and result.is_valid
    assert result.gesture is gestures[5]
    assert result.reason == "settled on PAPER"
    assert result.history_text() == "RRRPPP."
    assert result.hand_frames == 6


@pytest.mark.parametrize(
    ("gestures", "reason"),
    [
        ([None, None], "no hand seen"),
        ([], "no hand seen"),
        ([hand(None), hand(None), None], "no confident rock, paper, or scissors"),
        ([hand(R), hand(P), hand(S), hand(R)], "no move held for 3 frames in a row"),
    ],
)
def test_decide_throw_explains_invalid_throws(gestures, reason):
    result = decide_throw(gestures, stable_frames=3)
    assert result.move is None and not result.is_valid
    assert result.gesture is None
    assert result.reason == reason


class FakeSource(FrameSource):
    """Frames 0.1 s apart starting at time 0, each tagged with its index in frame_id."""

    def __init__(self, count: int) -> None:
        self.count = count
        self.next = 0

    def start(self) -> None:
        pass

    def read(self, timeout_s: float = 1.0) -> Frame:
        if self.next >= self.count:
            raise AssertionError("read past the end of the fake stream")
        frame = Frame(self.next, self.next * 0.1, np.zeros((2, 2, 3), dtype=np.uint8))
        self.next += 1
        return frame

    def stop(self) -> None:
        pass


class FakeRecognizer:
    """Returns a scripted move per frame_id and records which frames it classified."""

    def __init__(self, moves: dict[int, Move | None]) -> None:
        self.moves = moves
        self.seen: list[int] = []

    def recognize(self, frame: Frame) -> HandGesture:
        self.seen.append(frame.frame_id)
        return hand(self.moves.get(frame.frame_id))


def test_read_throw_only_classifies_frames_inside_the_window():
    # Shoot at t=0.3 with a 0.45 s window: frames at 0.3 to 0.7 count, 0.8 ends the read.
    moves = {0: R, 1: R, 2: R, 3: R, 4: P, 5: P, 6: P, 7: P, 8: S}
    recognizer = FakeRecognizer(moves)
    source = FakeSource(count=20)
    shown = []
    result = read_throw(
        source,
        recognizer,
        shoot_time=0.3,
        window_s=0.45,
        stable_frames=3,
        on_frame=lambda frame, gesture: shown.append((frame.frame_id, gesture is not None)),
    )
    assert recognizer.seen == [3, 4, 5, 6, 7]
    assert result.move is P
    assert result.history_text() == "RPPPP"
    # Countdown frames are shown without a gesture, and the frame past the window is not shown.
    assert shown == [(0, False), (1, False), (2, False)] + [(i, True) for i in range(3, 8)]
    assert source.next == 9


def test_with_depth_panel_adds_depth_beside_color_only_when_there_is_depth():
    bgr = np.zeros((4, 6, 3), dtype=np.uint8)
    no_depth = Frame(0, 0.0, np.zeros((4, 6, 3), dtype=np.uint8))
    assert with_depth_panel(bgr, no_depth) is bgr

    depth = np.full((4, 6), 500, dtype=np.uint16)
    depth[0, 0] = 0
    frame = Frame(0, 0.0, np.zeros((4, 6, 3), dtype=np.uint8), depth=depth, depth_scale=0.001)
    combined = with_depth_panel(bgr, frame)
    assert combined.shape == (4, 12, 3)
    # Missing depth stays black, real readings are colored.
    assert combined[0, 6].tolist() == [0, 0, 0]
    assert combined[1, 7].any()


def test_with_banner_adds_a_bar_above_without_touching_the_image():
    bgr = np.full((240, 320, 3), 7, dtype=np.uint8)
    combined = with_banner(bgr, "SHOOT!")
    assert combined.shape == (280, 320, 3)
    assert combined[:40].any()
    assert (combined[40:] == 7).all()
