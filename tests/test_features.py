from types import SimpleNamespace

import numpy as np

from rps_vision.gesture.features import (
    NUM_FEATURES,
    landmark_features,
    landmarks_to_points,
    mirror_features,
)

RNG = np.random.default_rng(0)


def random_hand() -> np.ndarray:
    """21 random landmarks in pixels, with the wrist first."""
    return RNG.uniform(0, 300, size=(21, 3)).astype(np.float32)


def test_landmarks_are_scaled_to_pixels():
    landmarks = [SimpleNamespace(x=0.5, y=0.25, z=-0.1)] * 21
    points = landmarks_to_points(landmarks, width=640, height=480)
    assert points.shape == (21, 3)
    np.testing.assert_allclose(points[0], [320, 120, -64])


def test_features_ignore_where_the_hand_is_and_how_big_it_is():
    hand = random_hand()
    moved_and_bigger = hand * 2.5 + np.array([40, -10, 5], dtype=np.float32)
    features = landmark_features(hand)
    assert features.shape == (NUM_FEATURES,)
    np.testing.assert_allclose(landmark_features(moved_and_bigger), features, atol=1e-5)


def test_features_put_the_wrist_at_the_origin_and_the_farthest_point_at_one():
    points = landmark_features(random_hand()).reshape(21, 3)
    np.testing.assert_allclose(points[0], 0)
    assert np.isclose(np.linalg.norm(points[:, :2], axis=1).max(), 1.0)


def test_features_keep_rotation():
    hand = random_hand()
    # Rotate the hand 90 degrees in the image plane around the wrist.
    turned = hand.copy()
    turned[:, 0] = hand[0, 0] - (hand[:, 1] - hand[0, 1])
    turned[:, 1] = hand[0, 1] + (hand[:, 0] - hand[0, 0])
    assert not np.allclose(landmark_features(turned), landmark_features(hand), atol=1e-3)


def test_mirror_flips_x_only_and_undoes_itself():
    features = landmark_features(random_hand())
    mirrored = mirror_features(features)
    np.testing.assert_allclose(mirrored.reshape(21, 3)[:, 0], -features.reshape(21, 3)[:, 0])
    np.testing.assert_allclose(mirrored.reshape(21, 3)[:, 1:], features.reshape(21, 3)[:, 1:])
    np.testing.assert_allclose(mirror_features(mirrored), features)


def test_mirror_works_on_a_batch():
    batch = np.stack([landmark_features(random_hand()) for _ in range(4)])
    mirrored = mirror_features(batch)
    assert mirrored.shape == batch.shape
    np.testing.assert_allclose(mirrored[2], mirror_features(batch[2]))
