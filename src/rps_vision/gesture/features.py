"""Turn MediaPipe hand landmarks into feature vectors for the rock, paper, scissors classifier."""

from __future__ import annotations

import numpy as np

NUM_LANDMARKS = 21
WRIST = 0
NUM_FEATURES = NUM_LANDMARKS * 3


def landmarks_to_points(landmarks, width: int, height: int) -> np.ndarray:
    """Convert MediaPipe's normalized landmarks to a 21x3 array in pixel units.

    x and y are scaled by the image size so the hand's shape is not stretched by the
    aspect ratio. MediaPipe's z uses roughly the same scale as x, so it is scaled by width.
    """
    return np.array(
        [[lm.x * width, lm.y * height, lm.z * width] for lm in landmarks], dtype=np.float32
    )


def landmark_features(points: np.ndarray) -> np.ndarray:
    """Flatten 21x3 pixel landmarks into a 63-value vector that ignores position and size.

    The wrist is moved to the origin and the hand is scaled so its farthest point is
    1 away from the wrist. Rotation is kept on purpose: a sideways fist and an upright
    fist should look different to the classifier.
    """
    centered = points - points[WRIST]
    # Scale by distance in the image plane only. MediaPipe's z is a rough estimate and
    # would make the scale jump around from frame to frame.
    scale = np.linalg.norm(centered[:, :2], axis=1).max()
    # Only zero when every landmark is on the wrist, which a real detection never gives.
    if scale > 0:
        centered = centered / scale
    return centered.reshape(-1).astype(np.float32)


def mirror_features(features: np.ndarray) -> np.ndarray:
    """Flip features left to right, turning a right hand's throw into a left hand's.

    Works on one 63-value vector or a batch of them.
    """
    flipped = features.reshape(*features.shape[:-1], NUM_LANDMARKS, 3).copy()
    # Features are centered on the wrist, so negating x mirrors the hand around a vertical
    # line through the wrist, and the mirrored hand stays centered.
    flipped[..., 0] *= -1
    return flipped.reshape(features.shape)
