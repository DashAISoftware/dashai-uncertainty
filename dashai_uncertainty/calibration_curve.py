from typing import List, Optional

from DashAI.back.core.artifacts import (
    Artifact,
    PlotlyArtifact,
    TableArtifact,
    TablePayload,
)
from DashAI.back.core.schema_fields import (
    BaseSchema,
    enum_field,
    int_field,
    schema_field,
)
from DashAI.back.core.schema_fields.utils import schema_placeholder_defaults
from DashAI.back.core.utils import MultilingualString
from DashAI.back.reports.base_report import (
    BaseReport,
    ReportError,
    resolve_class_names,
)
from DashAI.back.reports.classification.roc_curve import probability_matrix

from dashai_uncertainty.calibration_metrics import brier_score, calibration_gaps


class CalibrationCurveSchema(BaseSchema):
    """How the predicted probabilities are grouped into bins."""

    n_bins: schema_field(
        int_field(ge=2, le=50),
        placeholder=5,
        description="Number of bins the predicted probabilities are grouped into.",
        alias=MultilingualString(en="Bins"),
    )
    strategy: schema_field(
        enum_field(enum=["uniform", "quantile"]),
        placeholder="uniform",
        description=(
            "How the bins are cut: uniform gives bins of equal width, quantile "
            "gives bins that hold the same number of rows."
        ),
        alias=MultilingualString(en="Strategy"),
    )


def bin_edges(values, n_bins: int, strategy: str):
    """Bin edges as scikit-learn's ``calibration_curve`` cuts them.

    Parameters
    ----------
    values : np.ndarray
        The probabilities to bin.
    n_bins : int
        Number of bins.
    strategy : str
        ``"uniform"`` for equal widths, ``"quantile"`` for equal counts.

    Returns
    -------
    np.ndarray
        ``n_bins + 1`` increasing edges.
    """
    import numpy as np

    if strategy == "quantile":
        return np.percentile(values, np.linspace(0, 1, n_bins + 1) * 100)
    return np.linspace(0.0, 1.0, n_bins + 1)


class CalibrationCurve(BaseReport):
    """Reliability diagram: how often the model is right at each confidence."""

    SCHEMA = CalibrationCurveSchema
    REQUIRES_PROBABILITIES: bool = True
    COMPATIBLE_COMPONENTS = [
        "TabularClassificationTask",
        "TextClassificationTask",
        "ImageClassificationTask",
    ]
    DISPLAY_NAME = MultilingualString(en="Calibration Curve")
    DESCRIPTION = MultilingualString(
        en=(
            "Reliability diagram comparing the predicted probabilities with how "
            "often they come true, with a histogram of the probabilities and "
            "the calibration errors."
        )
    )
    COLOR: str = "#AB47BC"
    ICON: str = "ShowChart"

    def __init__(self, **kwargs) -> None:
        """Validate the binning parameters.

        Parameters
        ----------
        **kwargs
            Values for ``CalibrationCurveSchema``; missing ones take their
            defaults and unknown ones are ignored.
        """
        values = self.SCHEMA.model_validate(
            {**schema_placeholder_defaults(type(self)), **kwargs}
        )
        self.n_bins = values.n_bins
        self.strategy = values.strategy

    def compute(
        self,
        y_true,
        y_pred,
        class_names: Optional[List[str]] = None,
    ) -> List[Artifact]:
        """Build the reliability diagram, the histogram and the error table.

        Parameters
        ----------
        y_true : ndarray
            Encoded true class indexes.
        y_pred : ndarray
            Class probability matrix.
        class_names : Optional[List[str]]
            Class labels in encoded order.

        Returns
        -------
        List[Artifact]
            The reliability diagram, the histogram of the probabilities on its
            horizontal axis and a table with the calibration errors.

        Raises
        ------
        ReportError
            If the model returned hard labels or the partition holds a single
            class.
        """
        import numpy as np
        import plotly.graph_objects as go
        from sklearn.calibration import calibration_curve

        probabilities = probability_matrix(y_pred)
        truth = np.asarray(y_true).ravel().astype(int)
        if np.unique(truth).size < 2:
            raise ReportError(
                "The partition holds a single class, so no calibration curve is "
                "defined."
            )
        names = resolve_class_names(class_names, probabilities.shape[1])
        predicted = probabilities.argmax(axis=1)
        confidence = probabilities.max(axis=1)
        correct = (predicted == truth).astype(float)

        if probabilities.shape[1] == 2:
            curves = [(names[1], truth == 1, probabilities[:, 1])]
            histogram_values = probabilities[:, 1]
            histogram_title = f"Predicted probability of {names[1]}"
        else:
            curves = [("Top label", correct, confidence)]
            curves += [
                (names[index], truth == index, probabilities[:, index])
                for index in range(probabilities.shape[1])
            ]
            histogram_values = confidence
            histogram_title = "Confidence of the predicted class"

        diagram = go.Figure()
        diagram.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Perfectly calibrated",
                line={"dash": "dash", "width": 1, "color": "#9e9e9e"},
                hoverinfo="skip",
            )
        )
        for name, outcome, values in curves:
            fraction, mean_probability = calibration_curve(
                outcome, values, n_bins=self.n_bins, strategy=self.strategy
            )
            diagram.add_trace(
                go.Scatter(
                    x=mean_probability.tolist(),
                    y=fraction.tolist(),
                    mode="lines+markers",
                    name=name,
                )
            )
        diagram.update_layout(
            title="Reliability diagram",
            xaxis={"title": "Mean predicted probability", "range": [0, 1]},
            yaxis={"title": "Fraction of positives", "range": [0, 1]},
            margin={"l": 20, "r": 20, "t": 50, "b": 40},
        )

        histogram = go.Figure(
            go.Histogram(
                x=histogram_values.tolist(),
                xbins={"start": 0.0, "end": 1.0, "size": 1.0 / self.n_bins},
                marker={"color": "#ab47bc"},
            )
        )
        histogram.update_layout(
            title=histogram_title,
            xaxis={"title": "Predicted probability", "range": [0, 1]},
            yaxis={"title": "Rows"},
            margin={"l": 20, "r": 20, "t": 50, "b": 40},
        )

        edges = bin_edges(confidence, self.n_bins, self.strategy)
        gaps, weights = calibration_gaps(confidence, correct, edges)
        rows = [
            [
                f"Expected calibration error ({self.n_bins} {self.strategy} bins)",
                round(float((gaps * weights).sum()), 4),
            ],
            ["Maximum calibration error", round(float(gaps.max()), 4)],
            ["Brier score", round(brier_score(truth, probabilities), 4)],
            ["Rows", int(truth.size)],
        ]
        table = TableArtifact(
            payload=TablePayload(columns=["Measure", "Value"], rows=rows),
            title="Calibration errors",
        )
        return [
            PlotlyArtifact(payload=diagram, title="Reliability diagram"),
            PlotlyArtifact(payload=histogram, title="Probability histogram"),
            table,
        ]
