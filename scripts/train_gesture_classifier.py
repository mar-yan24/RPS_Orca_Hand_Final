"""Train a rock, paper, scissors classifier on MediaPipe hand landmarks.

The dataset is a folder with one subfolder of images per label, for example
data/gestures/rps_data_sample/{rock,paper,scissors,none}/*.jpg. Each image is run
through MediaPipe's Hand Landmarker, the 21 landmarks become a feature vector, and
several scikit-learn classifiers are compared with cross-validation. The best one is
scored on a held-out test set, then retrained on every image and saved.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from sklearn.base import ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from rps_vision.gesture.features import landmark_features, landmarks_to_points, mirror_features
from rps_vision.gesture.recognizer import (
    DEFAULT_CLASSIFIER_PATH,
    DEFAULT_LANDMARKER_PATH,
    DEFAULT_MIN_SCORE,
)

logger = logging.getLogger("train_gesture_classifier")

REPO = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class Dataset:
    """Landmark features for every image the Hand Landmarker found a hand in."""

    features: np.ndarray
    labels: np.ndarray
    paths: np.ndarray


def candidate_models(seed: int) -> dict[str, ClassifierMixin]:
    """The classifiers to compare. Each one can report a probability per label.

    The scaler gives every feature mean 0 and spread 1, which logistic regression, k-NN,
    the SVM, and the MLP need to train well. Random forests split on raw values and don't.
    """
    return {
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        "k-nearest neighbors": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "SVM (RBF kernel)": make_pipeline(
            StandardScaler(),
            # An SVM only gives a decision score. Calibration turns it into probabilities
            # so it can use the same score threshold as the others.
            CalibratedClassifierCV(SVC(random_state=seed), ensemble=False),
        ),
        "random forest": RandomForestClassifier(n_estimators=300, random_state=seed),
        "small neural net (MLP)": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=3000, random_state=seed),
        ),
    }


def extract_landmarks(data_dir: Path, landmarker_path: Path) -> Dataset:
    """Run the Hand Landmarker on every image and keep the ones where it found a hand."""
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(landmarker_path)), num_hands=1
    )
    features, labels, paths = [], [], []
    with vision.HandLandmarker.create_from_options(options) as landmarker:
        for label_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
            images = sorted(p for p in label_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
            found = 0
            for path in images:
                bgr = cv2.imread(str(path))
                if bgr is None:
                    logger.warning("Could not read %s", path)
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                if not result.hand_landmarks:
                    continue
                height, width = rgb.shape[:2]
                points = landmarks_to_points(result.hand_landmarks[0], width, height)
                features.append(landmark_features(points))
                labels.append(label_dir.name)
                paths.append(str(path))
                found += 1
            logger.info("%-9s hand found in %d of %d images", label_dir.name, found, len(images))
    return Dataset(np.array(features), np.array(labels), np.array(paths))


def with_mirrored(features: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Add a left-right flipped copy of every example, so either hand can throw."""
    return np.concatenate([features, mirror_features(features)]), np.concatenate([labels, labels])


def fit(model: ClassifierMixin, features: np.ndarray, labels: np.ndarray) -> ClassifierMixin:
    """Train a fresh copy of model on the examples plus their mirror images.

    clone() matters: scikit-learn's fit() changes the model in place, so without a copy
    every cross-validation fold would keep training the same model.
    """
    return clone(model).fit(*with_mirrored(features, labels))


def cross_validate(
    model: ClassifierMixin, features: np.ndarray, labels: np.ndarray, seed: int
) -> np.ndarray:
    """Accuracy on each of 5 folds.

    Mirroring is applied to the training folds only. If a photo's mirror image were in the
    training fold while the photo itself was being tested, the score would be inflated.
    """
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = []
    for train, test in folds.split(features, labels):
        trained = fit(model, features[train], labels[train])
        scores.append(accuracy_score(labels[test], trained.predict(features[test])))
    return np.array(scores)


def report_test(
    model: ClassifierMixin, features: np.ndarray, labels: np.ndarray, paths: np.ndarray
) -> None:
    """Print accuracy, the confusion matrix, and every test image rejected or misread."""
    probabilities = model.predict_proba(features)
    predicted = model.classes_[probabilities.argmax(axis=1)]
    scores = probabilities.max(axis=1)
    confident = scores > DEFAULT_MIN_SCORE

    print(f"\nTest accuracy: {accuracy_score(labels, predicted):.1%} on {len(labels)} images")
    print(classification_report(labels, predicted, digits=3))
    print("Confusion matrix (rows are the true label, columns the prediction):")
    names = list(model.classes_)
    print(" " * 10 + "".join(f"{name:>10}" for name in names))
    for name, row in zip(names, confusion_matrix(labels, predicted, labels=names), strict=True):
        print(f"{name:>10}" + "".join(f"{count:>10}" for count in row))

    print(f"\nWith the {DEFAULT_MIN_SCORE:.0%} threshold:")
    print(f"  {confident.mean():.1%} of test images score above it")
    if confident.any():
        accuracy = accuracy_score(labels[confident], predicted[confident])
        print(f"  {accuracy:.1%} of those are correct")
    for i in np.flatnonzero(~confident | (predicted != labels)):
        outcome = "rejected" if not confident[i] else "WRONG"
        name = Path(paths[i]).name
        print(f"  {outcome:>8}: {labels[i]} -> {predicted[i]} {scores[i]:.2f}  {name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=REPO / "data/gestures/rps_data_sample")
    parser.add_argument("--landmarker", type=Path, default=DEFAULT_LANDMARKER_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_CLASSIFIER_PATH)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args()
    for path in (args.data, args.landmarker):
        if not path.exists():
            logger.error("%s not found", path)
            return 1

    data = extract_landmarks(args.data, args.landmarker)
    train_x, test_x, train_y, test_y, _, test_paths = train_test_split(
        data.features,
        data.labels,
        data.paths,
        test_size=args.test_size,
        stratify=data.labels,
        random_state=args.seed,
    )

    print(f"\n5-fold cross-validation on {len(train_y)} training images:")
    candidates = candidate_models(args.seed)
    results = {}
    for name, model in candidates.items():
        scores = cross_validate(model, train_x, train_y, args.seed)
        results[name] = scores.mean()
        print(f"  {name:<24} {scores.mean():.1%} +/- {scores.std():.1%}")
    best = max(results, key=results.get)
    print(f"\nBest: {best}")

    # Score on photos the model never trained on, then retrain on every photo for the
    # model that gets saved.
    report_test(fit(candidates[best], train_x, train_y), test_x, test_y, test_paths)
    final = fit(candidates[best], data.features, data.labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "name": best}, args.output)
    print(f"\nSaved {best} trained on all {len(data.labels)} images to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
