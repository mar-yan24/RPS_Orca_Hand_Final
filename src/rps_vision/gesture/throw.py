"""Read the player's throw from the frames right after "shoot".

Before "shoot" the player is pumping a fist, which reads as rock, so those frames are
skipped. Right after "shoot" the hand is still changing shape: a paper starts as the
fist from the countdown and opens over a few frames. So every frame in a short window
after "shoot" is classified, and the throw is the move the hand settled on last: the
final run of at least stable_frames frames in a row with the same confident move.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from rps_vision.camera.base import FrameSource
from rps_vision.gesture.recognizer import GestureRecognizer, HandGesture, Move
from rps_vision.types import Frame

# Seconds after "shoot" to keep reading. Covers reacting to "shoot" (about 0.25 s), opening
# a paper or scissors out of the countdown fist, and holding it for a few frames.
DEFAULT_WINDOW_S = 1.0
# Frames in a row a move must hold to count. About 0.1 s at 30 fps.
DEFAULT_STABLE_FRAMES = 3


@dataclass(frozen=True, slots=True)
class ThrowResult:
    """What the player threw, or why no valid throw was read."""

    # The settled move, or None for an invalid throw.
    move: Move | None
    # The last frame of the run that decided the move, None for an invalid throw.
    gesture: HandGesture | None
    # Short explanation, e.g. "settled on PAPER" or "no hand seen".
    reason: str
    # Per-frame result in the window: the confident move, or None.
    history: tuple[Move | None, ...]
    # Frames in the window that had a hand in them.
    hand_frames: int

    @property
    def is_valid(self) -> bool:
        """Whether a move was read."""
        return self.move is not None

    def history_text(self) -> str:
        """The window as one letter per frame, e.g. "RRR..PPPPP" (. is no confident move)."""
        return "".join("." if move is None else move.name[0] for move in self.history)


def settled_move(moves: Sequence[Move | None], stable_frames: int) -> tuple[Move | None, int]:
    """Return the move of the last run of at least stable_frames equal moves, and its last index.

    Returns (None, -1) when no move held for stable_frames frames in a row.
    """
    settled, settled_index = None, -1
    run_move, run_length = None, 0
    for index, move in enumerate(moves):
        if move is not None and move == run_move:
            run_length += 1
        else:
            # A new run starts here. A frame without a move starts an empty run, so it
            # breaks a run in progress without counting toward the next one.
            run_move, run_length = move, 1 if move is not None else 0
        # Keep overwriting, so the run that ends last in the window wins.
        if run_move is not None and run_length >= stable_frames:
            settled, settled_index = run_move, index
    return settled, settled_index


def decide_throw(
    gestures: Sequence[HandGesture | None], stable_frames: int = DEFAULT_STABLE_FRAMES
) -> ThrowResult:
    """Turn the recognizer's per-frame results from the window into one throw."""
    history = tuple(None if gesture is None else gesture.move for gesture in gestures)
    hand_frames = sum(gesture is not None for gesture in gestures)
    move, index = settled_move(history, stable_frames)
    if move is not None:
        reason = f"settled on {move.name}"
    elif hand_frames == 0:
        reason = "no hand seen"
    elif all(move is None for move in history):
        reason = "no confident rock, paper, or scissors"
    else:
        reason = f"no move held for {stable_frames} frames in a row"
    return ThrowResult(
        move=move,
        gesture=gestures[index] if move is not None else None,
        reason=reason,
        history=history,
        hand_frames=hand_frames,
    )


def read_throw(
    source: FrameSource,
    recognizer: GestureRecognizer,
    shoot_time: float,
    *,
    window_s: float = DEFAULT_WINDOW_S,
    stable_frames: int = DEFAULT_STABLE_FRAMES,
    on_frame: Callable[[Frame, HandGesture | None], None] | None = None,
    read_timeout_s: float = 2.0,
) -> ThrowResult:
    """Read frames until window_s after shoot_time and return the player's throw.

    shoot_time is a time.monotonic() value, the same clock as Frame.timestamp. It can be
    in the future: frames that arrive before it are skipped without being classified, so
    this can be called at the start of the countdown. It always reads the whole window,
    so it returns about window_s after "shoot".

    on_frame, if given, is called with every frame read, and the recognizer's result for
    frames in the window (None before "shoot"). Use it to show the feed.
    """
    gestures: list[HandGesture | None] = []
    deadline = shoot_time + window_s
    while True:
        frame = source.read(timeout_s=read_timeout_s)
        # The first frame past the deadline ends the read and is dropped, not classified.
        if frame.timestamp > deadline:
            break
        gesture = None
        if frame.timestamp >= shoot_time:
            gesture = recognizer.recognize(frame)
            gestures.append(gesture)
        if on_frame is not None:
            on_frame(frame, gesture)
    return decide_throw(gestures, stable_frames)
