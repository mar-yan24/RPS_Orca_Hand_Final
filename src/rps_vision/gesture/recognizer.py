"""Classify the player's hand as rock, paper, or scissors.

MediaPipe's Hand Landmarker finds the hand's 21 landmarks, and our own classifier,
trained by scripts/train_gesture_classifier.py, reads them as rock, paper, scissors, or none.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol, Self

import cv2
import joblib
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from rps_vision.camera.depth import DepthRange, depth_mask
from rps_vision.gesture.features import landmark_features, landmarks_to_points
from rps_vision.types import Frame

# This file is src/rps_vision/gesture/recognizer.py, so parents[3] is the repo root.
MODELS_DIR = Path(__file__).resolve().parents[3] / "models"
DEFAULT_LANDMARKER_PATH = MODELS_DIR / "hand_landmarker.task"
DEFAULT_CLASSIFIER_PATH = MODELS_DIR / "rps_classifier.joblib"
LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

# A gesture only counts when the classifier's score is strictly above this.
DEFAULT_MIN_SCORE = 0.70
# Fraction of the landmark box's larger side added on every edge. Landmarks sit at the
# joints and fingertip centers, so a box drawn tight around them cuts off the fingertips.
BOX_PADDING = 0.15
# Fraction of the depth blob's larger side added on every edge of the crop handed to
# MediaPipe. Its palm detector needs some margin around the hand to find it.
REGION_PADDING = 0.25
# Depth blobs smaller than this many pixels are sensor noise, not a hand.
MIN_REGION_AREA = 400


class Move(enum.Enum):
    """A rock, paper, scissors throw."""

    ROCK = "rock"
    PAPER = "paper"
    SCISSORS = "scissors"


# Classifier labels that stand for a move. The classifier's other label, "none", is not a throw.
LABEL_TO_MOVE: dict[str, Move] = {move.value: move for move in Move}


class Classifier(Protocol):
    """The parts of a trained scikit-learn classifier the recognizer uses."""

    classes_: np.ndarray

    def predict_proba(self, features: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Pixel box, half-open: x0 <= x < x1 and y0 <= y < y1."""

    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    def crop(self, image: np.ndarray) -> np.ndarray:
        """Return the part of image inside this box."""
        return image[self.y0 : self.y1, self.x0 : self.x1]


@dataclass(frozen=True, slots=True)
class HandGesture:
    """The gesture the classifier saw on one hand.

    move is set only when label is a move and score is above the threshold, so
    `gesture.move is None` means "not a valid throw".
    """

    # Classifier label: "rock", "paper", "scissors" or "none".
    label: str
    # Classifier probability for label, 0 to 1.
    score: float
    move: Move | None
    # Padded box around the landmarks, in full-frame pixels.
    bbox: BoundingBox
    # 21x2 pixel (x, y) coordinates in the full frame, even when MediaPipe saw a crop.
    landmarks: np.ndarray

    @property
    def is_valid(self) -> bool:
        """Whether this is a confident rock, paper, or scissors."""
        return self.move is not None


def classify(label: str, score: float, min_score: float = DEFAULT_MIN_SCORE) -> Move | None:
    """Return the move for label if score is strictly above min_score, else None."""
    move = LABEL_TO_MOVE.get(label)
    return move if move is not None and score > min_score else None


def landmark_box(
    landmarks: np.ndarray, width: int, height: int, padding: float = BOX_PADDING
) -> BoundingBox:
    """Padded box around pixel landmarks, clipped to a width x height image."""
    x_min, y_min = landmarks.min(axis=0)
    x_max, y_max = landmarks.max(axis=0)
    pad = padding * max(x_max - x_min, y_max - y_min)
    return BoundingBox(
        x0=int(np.clip(np.floor(x_min - pad), 0, width)),
        y0=int(np.clip(np.floor(y_min - pad), 0, height)),
        x1=int(np.clip(np.ceil(x_max + pad), 0, width)),
        y1=int(np.clip(np.ceil(y_max + pad), 0, height)),
    )


def hand_region(
    mask: np.ndarray, padding: float = REGION_PADDING, min_area: int = MIN_REGION_AREA
) -> BoundingBox | None:
    """Square box around the largest blob in mask, padded and clipped, or None if too small.

    mask marks the pixels inside the depth band. With one player, the largest blob in it is
    their throwing hand and forearm. The box is a square sized by the blob's longer side, so
    fingers spread out to the side of a long, thin arm blob still fit inside it.
    """
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    # Component 0 is always the background, so only one component means the mask is empty.
    if count <= 1:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = (int(v) for v in stats[largest])
    if area < min_area:
        return None
    half = max(w, h) * (0.5 + padding)
    cx, cy = x + w / 2, y + h / 2
    height, width = mask.shape
    return BoundingBox(
        x0=int(max(0, np.floor(cx - half))),
        y0=int(max(0, np.floor(cy - half))),
        x1=int(min(width, np.ceil(cx + half))),
        y1=int(min(height, np.ceil(cy + half))),
    )


def interpret(
    result: Any,
    classifier: Classifier,
    width: int,
    height: int,
    min_score: float = DEFAULT_MIN_SCORE,
    padding: float = BOX_PADDING,
    region: BoundingBox | None = None,
) -> list[HandGesture]:
    """Classify each hand in a MediaPipe HandLandmarkerResult.

    width and height are the full frame's size. If MediaPipe ran on a crop, region is that
    crop, and landmarks are mapped back to full-frame pixels.
    """
    if not result.hand_landmarks:
        return []
    # MediaPipe's landmarks are fractions of the image it was given, which is the crop
    # when there is one, so they are scaled by the crop's size and shifted by its corner.
    crop_width, crop_height = (width, height) if region is None else (region.width, region.height)
    origin = np.array([0, 0] if region is None else [region.x0, region.y0], dtype=np.float32)

    # Features ignore where the hand is and how big it is, so computing them in crop pixels
    # gives the same values the classifier was trained on with full photos.
    crop_points = [landmarks_to_points(lm, crop_width, crop_height) for lm in result.hand_landmarks]
    probabilities = classifier.predict_proba(np.stack([landmark_features(p) for p in crop_points]))

    hands = []
    for points, scores in zip(crop_points, probabilities, strict=True):
        best = int(np.argmax(scores))
        label, score = str(classifier.classes_[best]), float(scores[best])
        landmarks = points[:, :2] + origin
        hands.append(
            HandGesture(
                label=label,
                score=score,
                move=classify(label, score, min_score),
                bbox=landmark_box(landmarks, width, height, padding),
                landmarks=landmarks,
            )
        )
    return hands


def load_classifier(path: Path | str = DEFAULT_CLASSIFIER_PATH) -> Classifier:
    """Load a classifier saved by scripts/train_gesture_classifier.py.

    The file is a pickle, which can run code when loaded, so only load files you trained.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Gesture classifier not found at {path}. "
            "Run `python scripts/train_gesture_classifier.py` first."
        )
    return joblib.load(path)["model"]


class GestureRecognizer:
    """Finds the player's hand with MediaPipe and classifies it as rock, paper, or scissors.

    With a depth_range and frames that carry depth, each frame is first cut down to the
    largest blob inside the band, with everything outside the band blacked out. MediaPipe's
    palm detector misses hands that fill only a small part of the frame, which is the usual
    case at arm's length, and the crop makes the hand large. Without depth, the whole frame
    is used.
    """

    def __init__(
        self,
        landmarker_path: Path | str = DEFAULT_LANDMARKER_PATH,
        classifier_path: Path | str = DEFAULT_CLASSIFIER_PATH,
        *,
        min_score: float = DEFAULT_MIN_SCORE,
        depth_range: DepthRange | None = None,
    ) -> None:
        landmarker_path = Path(landmarker_path)
        if not landmarker_path.is_file():
            raise FileNotFoundError(
                f"Hand landmarker model not found at {landmarker_path}. "
                "Run `python scripts/download_models.py` first."
            )
        self.classifier = load_classifier(classifier_path)
        self.min_score = min_score
        self.depth_range = depth_range
        # Crop used for the last frame, None when the whole frame was used. Kept for drawing,
        # since the crop is worth showing even when no hand was found in it.
        self.last_region: BoundingBox | None = None
        # IMAGE mode treats every frame on its own. MediaPipe's VIDEO mode tracks the hand
        # between frames instead, and loses it when the depth crop moves.
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(landmarker_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def recognize(self, frame: Frame) -> HandGesture | None:
        """Return the hand in frame, or None if no hand was found."""
        rgb, region = frame.rgb, None
        mask = None if self.depth_range is None else depth_mask(frame, self.depth_range)
        if mask is not None:
            region = hand_region(mask)
            # Nothing is inside the depth band, so there is no hand to look for.
            if region is None:
                self.last_region = None
                return None
            # Black out everything outside the depth band, like camera.depth.apply_depth_mask
            # but only inside the crop and reusing the mask computed above.
            in_band = region.crop(mask)[..., np.newaxis]
            rgb = np.where(in_band, region.crop(frame.rgb), np.uint8(0))
        self.last_region = region

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(image)
        height, width = frame.rgb.shape[:2]
        hands = interpret(result, self.classifier, width, height, self.min_score, region=region)
        return hands[0] if hands else None

    def close(self) -> None:
        """Release the MediaPipe graph."""
        self._landmarker.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
