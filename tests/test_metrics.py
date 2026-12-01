import numpy as np
import pytest
from sklearn.metrics import brier_score_loss

from dashai_uncertainty.calibration_metrics import (
    BrierScore,
    ExpectedCalibrationError,
)


@pytest.mark.parametrize("metric", [BrierScore, ExpectedCalibrationError])
@pytest.mark.parametrize("n_classes", [2, 3])
def test_certain_and_correct_predictions_score_zero(label_dataset, metric, n_classes):
    labels = np.arange(12) % n_classes
    probabilities = np.eye(n_classes)[labels]

    assert metric.score(label_dataset(labels), probabilities) == 0.0


@pytest.mark.parametrize(
    ("labels", "probabilities", "expected"),
    [
        ([0], [[0.8, 0.2]], 0.04),
        ([1], [[0.8, 0.2]], 0.64),
        ([0, 1, 2], [[1 / 3, 1 / 3, 1 / 3]] * 3, 2 / 3),
        ([2], [[1.0, 0.0, 0.0]], 2.0),
    ],
)
def test_brier_score_matches_hand_computed_values(
    label_dataset, labels, probabilities, expected
):
    score = BrierScore.score(label_dataset(labels), np.array(probabilities))
    assert score == pytest.approx(expected)


@pytest.mark.parametrize("n_classes", [2, 3, 5])
def test_brier_score_equals_scikit_learn(label_dataset, n_classes):
    rng = np.random.default_rng(n_classes)
    labels = rng.integers(0, n_classes, 200)
    probabilities = rng.dirichlet(np.ones(n_classes), 200)

    expected = brier_score_loss(
        labels, probabilities, labels=list(range(n_classes)), scale_by_half="auto"
    )

    assert BrierScore.score(label_dataset(labels), probabilities) == pytest.approx(
        expected
    )


def test_expected_calibration_error_is_the_gap_between_confidence_and_accuracy(
    label_dataset,
):
    labels = np.array([0, 1] * 10)
    probabilities = np.tile([0.9, 0.1], (20, 1))

    score = ExpectedCalibrationError.score(label_dataset(labels), probabilities)

    assert score == pytest.approx(0.4)


def test_expected_calibration_error_weights_each_bin_by_its_rows(label_dataset):
    labels = np.array([0, 0, 0, 1])
    probabilities = np.array([[0.95, 0.05], [0.95, 0.05], [0.95, 0.05], [0.55, 0.45]])

    score = ExpectedCalibrationError.score(label_dataset(labels), probabilities)

    assert score == pytest.approx(0.75 * 0.05 + 0.25 * 0.55)
