from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mediapipe")

from rps_vision.camera.depth import DepthRange  # noqa: E402
from rps_vision.gesture.overlay import draw_gesture, gesture_text  # noqa: E402
from rps_vision.gesture.recognizer import (  # noqa: E402
    DEFAULT_CLASSIFIER_PATH,
    DEFAULT_LANDMARKER_PATH,
    BoundingBox,
    GestureRecognizer,
    Move,
    classify,
    hand_region,
    interpret,
    landmark_box,
)
from rps_vision.types import Frame  # noqa: E402

WIDTH, HEIGHT = 200, 100
LABELS = ["none", "paper", "rock", "scissors"]


class FakeClassifier:
    """Stand-in for the trained classifier that gives each hand a chosen label and score."""

    classes_ = np.array(LABELS)

    def __init__(self, *predictions: tuple[str, float]) -> None:
        self.predictions = predictions
        self.features: np.ndarray | None = None

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        self.features = features
        rows = []
        for label, score in self.predictions:
            # Spread the remaining probability over the other labels.
            row = np.full(len(LABELS), (1 - score) / (len(LABELS) - 1))
            row[LABELS.index(label)] = score
            rows.append(row)
        return np.array(rows)


def fake_result(*hands: list[tuple[float, float]]) -> SimpleNamespace:
    """A stand-in HandLandmarkerResult with the given normalized (x, y) points per hand."""
    return SimpleNamespace(
        hand_landmarks=[[SimpleNamespace(x=x, y=y, z=0.0) for x, y in points] for points in hands]
    )


def classify_one(label: str, score: float, points: list[tuple[float, float]], **kwargs) -> tuple:
    """Run interpret on one hand whose classifier prediction is (label, score)."""
    classifier = FakeClassifier((label, score))
    [hand] = interpret(fake_result(points), classifier, WIDTH, HEIGHT, **kwargs)
    return hand, classifier


@pytest.mark.parametrize(
    ("label", "move"),
    [("rock", Move.ROCK), ("paper", Move.PAPER), ("scissors", Move.SCISSORS)],
)
def test_confident_rps_labels_map_to_moves(label, move):
    assert classify(label, 0.95) is move


def test_score_must_be_strictly_above_seventy_percent():
    assert classify("scissors", 0.71) is Move.SCISSORS
    assert classify("scissors", 0.70) is None
    assert classify("scissors", 0.5) is None


def test_none_is_never_a_move():
    assert classify("none", 0.99) is None


def test_landmark_box_pads_and_clips_to_the_image():
    points = np.array([[10.0, 20.0], [50.0, 60.0]], dtype=np.float32)
    # 40 px span with 25% padding adds 10 px per side, and the left edge clips at 0.
    assert landmark_box(points, 55, 100, padding=0.25) == BoundingBox(0, 10, 55, 70)


def test_bounding_box_crop():
    image = np.arange(5 * 6).reshape(5, 6)
    assert BoundingBox(1, 2, 4, 4).crop(image).tolist() == [[13, 14, 15], [19, 20, 21]]


def test_interpret_scales_landmarks_to_pixels_and_picks_the_top_label():
    hand, _ = classify_one("paper", 0.9, [(0.25, 0.5), (0.5, 0.75)], padding=0.0)
    assert hand.label == "paper" and hand.score == pytest.approx(0.9)
    assert hand.move is Move.PAPER and hand.is_valid
    assert hand.landmarks.tolist() == [[50.0, 50.0], [100.0, 75.0]]
    assert hand.bbox == BoundingBox(50, 50, 100, 75)


def test_interpret_maps_crop_landmarks_back_to_the_full_frame():
    region = BoundingBox(100, 20, 180, 100)
    points = [(0.0, 0.0), (0.5, 1.0)]
    hand, _ = classify_one("scissors", 0.9, points, padding=0.0, region=region)
    assert hand.landmarks.tolist() == [[100.0, 20.0], [140.0, 100.0]]
    assert hand.bbox == BoundingBox(100, 20, 140, 100)


def test_interpret_gives_the_classifier_one_feature_row_per_hand():
    classifier = FakeClassifier(("rock", 0.9), ("none", 0.8))
    result = fake_result([(0.1, 0.1), (0.2, 0.3)], [(0.5, 0.5), (0.9, 0.6)])
    hands = interpret(result, classifier, WIDTH, HEIGHT)
    assert [hand.label for hand in hands] == ["rock", "none"]
    # Two hands, two landmarks each with x, y and z.
    assert classifier.features.shape == (2, 6)


def test_hand_region_is_a_padded_square_around_the_largest_blob():
    mask = np.zeros((100, 200), dtype=bool)
    # Small speck that should be ignored.
    mask[0:3, 0:3] = True
    # 40x20 hand blob centered at (120, 50).
    mask[40:60, 100:140] = True
    # Side 40 * (1 + 2 * 0.25) = 60, centered on the blob.
    assert hand_region(mask, padding=0.25, min_area=10) == BoundingBox(90, 20, 150, 80)


def test_hand_region_clips_to_the_image():
    mask = np.zeros((100, 200), dtype=bool)
    mask[0:20, 180:200] = True
    assert hand_region(mask, padding=0.5, min_area=10) == BoundingBox(170, 0, 200, 30)


def test_hand_region_ignores_empty_and_tiny_masks():
    mask = np.zeros((100, 200), dtype=bool)
    assert hand_region(mask) is None
    mask[0:5, 0:5] = True
    assert hand_region(mask, min_area=100) is None


def test_interpret_keeps_unconfident_hands_without_a_move():
    hand, _ = classify_one("scissors", 0.6, [(0.1, 0.1), (0.2, 0.2)])
    assert hand.move is None and not hand.is_valid
    assert gesture_text(hand) == "scissors 0.60 (low confidence)"


def test_none_label_is_shown_as_not_a_move():
    hand, _ = classify_one("none", 0.95, [(0.1, 0.1), (0.2, 0.2)])
    assert hand.move is None
    assert gesture_text(hand) == "none 0.95 (not a move)"


def test_interpret_with_no_hands_skips_the_classifier():
    classifier = FakeClassifier()
    assert interpret(fake_result(), classifier, WIDTH, HEIGHT) == []
    assert classifier.features is None


def test_draw_gesture_marks_the_box_in_place():
    hand, _ = classify_one("rock", 0.9, [(0.3, 0.4), (0.6, 0.8)])
    bgr = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    assert draw_gesture(bgr, hand) is bgr
    assert bgr.any()
    assert gesture_text(hand) == "ROCK 0.90"


needs_model = pytest.mark.skipif(
    not (DEFAULT_LANDMARKER_PATH.is_file() and DEFAULT_CLASSIFIER_PATH.is_file()),
    reason="run scripts/download_models.py and scripts/train_gesture_classifier.py first",
)


@needs_model
def test_recognizer_finds_no_hand_in_a_blank_frame():
    with GestureRecognizer() as recognizer:
        assert recognizer.recognize(Frame(0, 0.0, np.zeros((240, 320, 3), np.uint8))) is None
        assert recognizer.last_region is None


@needs_model
def test_recognizer_crops_to_the_depth_blob():
    depth = np.full((240, 320), 3000, dtype=np.uint16)
    depth[100:140, 200:240] = 500
    frame = Frame(
        frame_id=0,
        timestamp=0.0,
        rgb=np.full((240, 320, 3), 128, dtype=np.uint8),
        depth=depth,
        depth_scale=0.001,
    )
    with GestureRecognizer(depth_range=DepthRange(0.2, 1.0)) as recognizer:
        assert recognizer.recognize(frame) is None
        assert recognizer.last_region == BoundingBox(190, 90, 250, 150)
        # Nothing inside the band means no hand, without running the model.
        far = Frame(1, 0.1, frame.rgb, np.full((240, 320), 3000, np.uint16), 0.001)
        assert recognizer.recognize(far) is None
        assert recognizer.last_region is None


def test_missing_landmarker_raises_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_models"):
        GestureRecognizer(tmp_path / "missing.task")


@pytest.mark.skipif(not DEFAULT_LANDMARKER_PATH.is_file(), reason="needs the landmarker")
def test_missing_classifier_raises_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_gesture_classifier"):
        GestureRecognizer(classifier_path=tmp_path / "missing.joblib")
