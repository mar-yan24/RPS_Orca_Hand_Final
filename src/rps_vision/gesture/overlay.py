"""Draw recognized gestures onto images with OpenCV."""

from __future__ import annotations

import cv2
import numpy as np

from rps_vision.camera.preview import colorize_depth
from rps_vision.gesture.recognizer import LABEL_TO_MOVE, BoundingBox, HandGesture
from rps_vision.types import Frame

# BGR colors.
VALID_COLOR = (0, 200, 0)
INVALID_COLOR = (0, 0, 230)
REGION_COLOR = (230, 160, 0)


def draw_region(bgr: np.ndarray, region: BoundingBox) -> np.ndarray:
    """Draw the depth crop that was handed to MediaPipe onto bgr in place and return it."""
    cv2.rectangle(bgr, (region.x0, region.y0), (region.x1 - 1, region.y1 - 1), REGION_COLOR, 1)
    return bgr


def gesture_text(gesture: HandGesture) -> str:
    """Short caption such as 'SCISSORS 0.93' or 'none 0.88 (not a move)'."""
    if gesture.move is not None:
        return f"{gesture.move.name} {gesture.score:.2f}"
    reason = "low confidence" if gesture.label in LABEL_TO_MOVE else "not a move"
    return f"{gesture.label} {gesture.score:.2f} ({reason})"


def draw_gesture(bgr: np.ndarray, gesture: HandGesture) -> np.ndarray:
    """Draw the hand's box, landmarks, and caption onto bgr in place and return it.

    Green means a valid throw, red means the hand was seen but is not a confident move.
    """
    color = VALID_COLOR if gesture.is_valid else INVALID_COLOR
    box = gesture.bbox
    cv2.rectangle(bgr, (box.x0, box.y0), (box.x1 - 1, box.y1 - 1), color, 2)
    for x, y in gesture.landmarks.astype(int):
        cv2.circle(bgr, (int(x), int(y)), 3, color, -1)

    text = gesture_text(gesture)
    (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    # Put the caption above the box, or inside it when the box touches the top edge.
    top = box.y0 - text_h - baseline - 4 if box.y0 >= text_h + baseline + 4 else box.y0
    cv2.rectangle(bgr, (box.x0, top), (box.x0 + text_w + 6, top + text_h + baseline + 4), color, -1)
    cv2.putText(
        bgr,
        text,
        (box.x0 + 3, top + text_h + 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return bgr


def with_banner(
    bgr: np.ndarray, text: str, color: tuple[int, int, int] = (255, 255, 255)
) -> np.ndarray:
    """Return bgr with a black bar on top holding large centered text, e.g. a countdown.

    The bar sits above the image instead of on it, so it never covers the player's hand.
    """
    bar_height = max(40, bgr.shape[0] // 6)
    bar = np.zeros((bar_height, bgr.shape[1], 3), dtype=np.uint8)
    # At font scale 1 this font's capitals are about 22 px tall, so this fills about half
    # the bar's height whatever the camera resolution.
    scale = bar_height / 50
    thickness = max(2, round(scale * 2))
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thickness)
    # Shrink long text, like a round's result, until it fits across the image.
    max_width = 0.95 * bgr.shape[1]
    if text_w > max_width:
        scale *= max_width / text_w
        thickness = max(1, round(scale * 2))
        (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thickness)
    # putText places text by its bottom-left corner, so this centers it in the bar.
    origin = ((bgr.shape[1] - text_w) // 2, (bar_height + text_h) // 2)
    cv2.putText(bar, text, origin, cv2.FONT_HERSHEY_DUPLEX, scale, color, thickness, cv2.LINE_AA)
    return np.vstack([bar, bgr])


def with_depth_panel(
    bgr: np.ndarray, frame: Frame, region: BoundingBox | None = None
) -> np.ndarray:
    """Return bgr with the frame's colorized depth image beside it, or bgr alone without depth.

    Near is red, far is blue, and pixels with no depth reading are black. region, the depth
    crop handed to MediaPipe, is outlined on the depth image too.
    """
    depth_m = frame.depth_meters()
    if depth_m is None:
        return bgr
    depth = colorize_depth(depth_m)
    if region is not None:
        draw_region(depth, region)
    return np.hstack([bgr, depth])
