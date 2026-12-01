from typing import TYPE_CHECKING, Tuple

from DashAI.back.core.utils import MultilingualString
from DashAI.back.metrics.classification_metric import (
    ClassificationMetric,
    prepare_to_metric,
)

if TYPE_CHECKING:
    import numpy as np

    from DashAI.back.dataloaders.classes.dashai_dataset import DashAIDataset

ECE_BINS = 15


def brier_score(labels: "np.ndarray", probabilities: "np.ndarray") -> float:
    """Mean squared distance between class probabilities and the true class.

    Parameters
    ----------
    labels : np.ndarray
        Encoded true class indexes.
    probabilities : np.ndarray
        A ``(n_samples, n_classes)`` probability matrix.

    Returns
    -------
    float
        The Brier score of the positive class for two classes (0 to 1), and
        the sum over classes otherwise (0 to 2).
    """
    import numpy as np

    probabilities = np.asarray(probabilities, dtype=float)
    onehot = np.eye(probabilities.shape[1])[np.asarray(labels).astype(int)]
    per_row = ((probabilities - onehot) ** 2).sum(axis=1)
    if probabilities.shape[1] == 2:
        return float(per_row.mean() / 2)
    return float(per_row.mean())


def calibration_gaps(
    confidence: "np.ndarray", correct: "np.ndarray", edges: "np.ndarray"
) -> Tuple["np.ndarray", "np.ndarray"]:
    """Gap between accuracy and mean confidence in every non empty bin.

    Parameters
    ----------
    confidence : np.ndarray
        Probability the model gave to its predicted class, one per row.
    correct : np.ndarray
        1 where the predicted class is the true class, else 0.
    edges : np.ndarray
        Increasing bin edges from 0 to 1; each bin holds the values above
        its lower edge up to and including its upper edge.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        The absolute gap of each non empty bin and the share of rows in it.
    """
    import numpy as np

    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=float)
    bins = np.searchsorted(np.asarray(edges)[1:-1], confidence)
    gaps = []
    weights = []
    for index in range(len(edges) - 1):
        members = bins == index
        if members.any():
            gaps.append(abs(correct[members].mean() - confidence[members].mean()))
            weights.append(members.mean())
    return np.asarray(gaps), np.asarray(weights)


class BrierScore(ClassificationMetric):
    """Mean squared distance between predicted probabilities and the true class."""

    DESCRIPTION = MultilingualString(
        en=(
            "Mean squared difference between the predicted class probabilities "
            "and the true class. 0 is perfect; lower is better. Binary problems "
            "use the positive class (0 to 1), multiclass problems sum over "
            "classes (0 to 2)."
        )
    )
    MAXIMIZE: bool = False

    @staticmethod
    def score(true_labels: "DashAIDataset", probs_pred_labels: "np.ndarray") -> float:
        """Calculate the Brier score.

        Parameters
        ----------
        true_labels : DashAIDataset
            A DashAI dataset with the encoded labels.
        probs_pred_labels : np.ndarray
            A ``(n_samples, n_classes)`` probability matrix.

        Returns
        -------
        float
            The Brier score, lower is better.
        """
        labels, _ = prepare_to_metric(true_labels, probs_pred_labels)
        return brier_score(labels, probs_pred_labels)


class ExpectedCalibrationError(ClassificationMetric):
    """Gap between confidence and accuracy, averaged over confidence bins."""

    DESCRIPTION = MultilingualString(
        en=(
            "How far the model's confidence is from its accuracy: the top class "
            "probability is split into 15 equal width bins and the gap between "
            "mean confidence and accuracy is averaged, weighted by bin size. "
            "0 is perfectly calibrated."
        )
    )
    MAXIMIZE: bool = False
    OPTIMIZABLE: bool = False

    @staticmethod
    def score(true_labels: "DashAIDataset", probs_pred_labels: "np.ndarray") -> float:
        """Calculate the top label expected calibration error with 15 bins.

        Parameters
        ----------
        true_labels : DashAIDataset
            A DashAI dataset with the encoded labels.
        probs_pred_labels : np.ndarray
            A ``(n_samples, n_classes)`` probability matrix.

        Returns
        -------
        float
            The expected calibration error, between 0 and 1.
        """
        import numpy as np

        labels, predicted = prepare_to_metric(true_labels, probs_pred_labels)
        confidence = np.asarray(probs_pred_labels, dtype=float).max(axis=1)
        correct = (predicted == labels).astype(float)
        edges = np.linspace(0.0, 1.0, ECE_BINS + 1)
        gaps, weights = calibration_gaps(confidence, correct, edges)
        return float((gaps * weights).sum())
