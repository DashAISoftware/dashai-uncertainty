from typing import TYPE_CHECKING, List, Optional, Tuple

from DashAI.back.core.artifacts import (
    Artifact,
    PlotlyArtifact,
    TableArtifact,
    TablePayload,
)
from DashAI.back.core.schema_fields import (
    BaseSchema,
    float_field,
    int_field,
    schema_field,
)
from DashAI.back.core.schema_fields.utils import schema_placeholder_defaults
from DashAI.back.core.utils import MultilingualString
from DashAI.back.reports.base_report import BaseReport, ReportError
from DashAI.back.reports.classification.roc_curve import probability_matrix
from DashAI.back.reports.regression.predicted_vs_actual import flat_predictions

if TYPE_CHECKING:
    import numpy as np

MIN_PART_ROWS = 10
CONFIDENCE_GRID_POINTS = 50


class ConformalSchema(BaseSchema):
    """Confidence level and calibration split of a split conformal report."""

    confidence: schema_field(
        float_field(gt=0.0, lt=1.0),
        placeholder=0.95,
        description=(
            "Share of evaluation rows whose true value should fall inside the "
            "prediction."
        ),
        alias=MultilingualString(en="Confidence"),
    )
    calibration_fraction: schema_field(
        float_field(ge=0.1, le=0.9),
        placeholder=0.5,
        description=(
            "Share of the partition's rows used to calibrate; the rest is used "
            "to measure coverage."
        ),
        alias=MultilingualString(en="Calibration fraction"),
    )
    random_state: schema_field(
        int_field(ge=0),
        placeholder=0,
        description="Seed of the shuffle that splits the rows.",
        alias=MultilingualString(en="Random state"),
    )


def split_rows(
    n_rows: int, calibration_fraction: float, random_state: int
) -> Tuple["np.ndarray", "np.ndarray"]:
    """Shuffle the rows and split them into calibration and evaluation parts.

    Parameters
    ----------
    n_rows : int
        Rows in the partition.
    calibration_fraction : float
        Share of the rows that go to the calibration part.
    random_state : int
        Seed of the shuffle.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Row indexes of the calibration part and of the evaluation part.

    Raises
    ------
    ReportError
        If either part holds fewer than 10 rows.
    """
    import numpy as np

    order = np.random.default_rng(random_state).permutation(n_rows)
    n_calibration = int(round(calibration_fraction * n_rows))
    calibration, evaluation = order[:n_calibration], order[n_calibration:]
    if len(calibration) < MIN_PART_ROWS or len(evaluation) < MIN_PART_ROWS:
        raise ReportError(
            f"Split conformal prediction needs at least {MIN_PART_ROWS} "
            f"calibration rows and {MIN_PART_ROWS} evaluation rows, but this "
            f"partition gives {len(calibration)} and {len(evaluation)}."
        )
    return calibration, evaluation


def confidence_grid():
    """Confidence levels the coverage curve is drawn over.

    Returns
    -------
    np.ndarray
        Evenly spaced levels from 0.5 to 0.99.
    """
    import numpy as np

    return np.round(np.linspace(0.5, 0.99, CONFIDENCE_GRID_POINTS), 4)


def coverage_figure(levels, coverage, size, size_title: str):
    """Plot empirical coverage and prediction size against the confidence level.

    Parameters
    ----------
    levels : list of float
        Confidence levels.
    coverage : list of float
        Empirical coverage at each level.
    size : list of float
        Mean prediction size at each level.
    size_title : str
        Axis title of the prediction size.

    Returns
    -------
    plotly.graph_objects.Figure
        Coverage on the left axis with the nominal diagonal, size on the right.
    """
    import plotly.graph_objects as go

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=[levels[0], levels[-1]],
            y=[levels[0], levels[-1]],
            mode="lines",
            name="Nominal coverage",
            line={"dash": "dash", "width": 1, "color": "#9e9e9e"},
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter(x=levels, y=coverage, mode="lines+markers", name="Coverage")
    )
    figure.add_trace(
        go.Scatter(x=levels, y=size, mode="lines", name=size_title, yaxis="y2")
    )
    figure.update_layout(
        title="Coverage and size over the confidence level",
        xaxis={"title": "Confidence"},
        yaxis={"title": "Empirical coverage"},
        yaxis2={"title": size_title, "overlaying": "y", "side": "right"},
        margin={"l": 20, "r": 20, "t": 50, "b": 40},
    )
    return figure


def measures_table(rows, title: str) -> TableArtifact:
    """Two column table of named measures.

    Parameters
    ----------
    rows : list of list
        ``[name, value]`` pairs.
    title : str
        Title shown above the table.

    Returns
    -------
    TableArtifact
        The table.
    """
    return TableArtifact(
        payload=TablePayload(columns=["Measure", "Value"], rows=rows), title=title
    )


class ConformalReport(BaseReport):
    """Shared parameters of the split conformal reports."""

    SCHEMA = ConformalSchema

    def __init__(self, **kwargs) -> None:
        """Validate the conformal parameters.

        Parameters
        ----------
        **kwargs
            Values for ``ConformalSchema``; missing ones take their defaults
            and unknown ones are ignored.
        """
        values = self.SCHEMA.model_validate(
            {**schema_placeholder_defaults(type(self)), **kwargs}
        )
        self.confidence = values.confidence
        self.calibration_fraction = values.calibration_fraction
        self.random_state = values.random_state

    def split(self, n_rows: int) -> Tuple["np.ndarray", "np.ndarray"]:
        """Split the partition into calibration and evaluation rows.

        Parameters
        ----------
        n_rows : int
            Rows in the partition.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            Row indexes of the calibration part and of the evaluation part.
        """
        return split_rows(n_rows, self.calibration_fraction, self.random_state)


class ConformalPredictionSets(ConformalReport):
    """Split conformal prediction sets for a classifier."""

    REQUIRES_PROBABILITIES: bool = True
    COMPATIBLE_COMPONENTS = [
        "TabularClassificationTask",
        "TextClassificationTask",
        "ImageClassificationTask",
    ]
    DISPLAY_NAME = MultilingualString(en="Conformal Prediction Sets")
    DESCRIPTION = MultilingualString(
        en=(
            "Calibrates part of the partition and returns sets of classes that "
            "hold the true class at the chosen confidence, with their coverage "
            "and size. Coverage holds only when rows are exchangeable, not for "
            "time ordered data."
        )
    )
    COLOR: str = "#5C6BC0"
    ICON: str = "TableChart"

    def compute(
        self,
        y_true,
        y_pred,
        class_names: Optional[List[str]] = None,
    ) -> List[Artifact]:
        """Calibrate on part of the rows and measure the sets on the rest.

        Parameters
        ----------
        y_true : ndarray
            Encoded true class indexes.
        y_pred : ndarray
            Class probability matrix.
        class_names : Optional[List[str]]
            Unused; the sets are summarised by their size.

        Returns
        -------
        List[Artifact]
            A table at the chosen confidence and a figure of coverage and mean
            set size over confidence levels from 0.5 to 0.99.

        Raises
        ------
        ReportError
            If the model returned hard labels or a part has fewer than 10
            rows.
        """
        import numpy as np
        from crepes import ConformalClassifier
        from crepes.extras import hinge

        probabilities = probability_matrix(y_pred)
        truth = np.asarray(y_true).ravel().astype(int)
        calibration, evaluation = self.split(truth.size)
        classes = np.arange(probabilities.shape[1])
        classifier = ConformalClassifier().fit(
            hinge(probabilities[calibration], classes, truth[calibration])
        )
        alphas = hinge(probabilities[evaluation])
        rows = np.arange(evaluation.size)

        def measure(confidence: float):
            sets = classifier.predict_set(
                alphas, confidence=confidence, smoothing=False
            )
            sizes = sets.sum(axis=1)
            coverage = float(sets[rows, truth[evaluation]].mean())
            return coverage, sizes

        coverage, sizes = measure(self.confidence)
        table = measures_table(
            [
                ["Confidence", self.confidence],
                ["Empirical coverage", round(coverage, 4)],
                ["Mean set size", round(float(sizes.mean()), 4)],
                ["Single class sets", round(float((sizes == 1).mean()), 4)],
                ["Empty sets", round(float((sizes == 0).mean()), 4)],
                ["Calibration rows", int(calibration.size)],
                ["Evaluation rows", int(evaluation.size)],
            ],
            "Prediction sets",
        )

        levels = confidence_grid()
        curve = [measure(float(level)) for level in levels]
        figure = coverage_figure(
            levels.tolist(),
            [round(point[0], 4) for point in curve],
            [round(float(point[1].mean()), 4) for point in curve],
            "Mean set size",
        )
        return [table, PlotlyArtifact(payload=figure, title="Coverage curve")]


class ConformalIntervals(ConformalReport):
    """Split conformal prediction intervals for a regressor."""

    REQUIRES_PROBABILITIES: bool = False
    COMPATIBLE_COMPONENTS = ["RegressionTask"]
    DISPLAY_NAME = MultilingualString(en="Conformal Intervals")
    DESCRIPTION = MultilingualString(
        en=(
            "Calibrates part of the partition and returns intervals around the "
            "predictions that hold the true value at the chosen confidence, "
            "with their coverage and width. Coverage holds only when rows are "
            "exchangeable, not for time ordered data."
        )
    )
    COLOR: str = "#FFA726"
    ICON: str = "MultilineChart"

    def compute(
        self,
        y_true,
        y_pred,
        class_names: Optional[List[str]] = None,
    ) -> List[Artifact]:
        """Calibrate on part of the rows and measure the intervals on the rest.

        Parameters
        ----------
        y_true : ndarray
            Ground truth values.
        y_pred : ndarray
            Model predictions.
        class_names : Optional[List[str]]
            Unused; always None for regression.

        Returns
        -------
        List[Artifact]
            A table at the chosen confidence, the evaluation rows with their
            intervals against the truth, and a figure of coverage and mean
            width over confidence levels from 0.5 to 0.99.

        Raises
        ------
        ReportError
            If the prediction does not hold one value per row, a part has
            fewer than 10 rows, or the calibration part is too small for the
            chosen confidence.
        """
        import warnings

        import numpy as np
        import plotly.graph_objects as go
        from crepes import ConformalRegressor

        truth, predictions = flat_predictions(y_true, y_pred)
        if truth.size != predictions.size:
            raise ReportError(
                "This report needs one predicted value per row, but the model "
                "returned a different shape."
            )
        calibration, evaluation = self.split(truth.size)
        regressor = ConformalRegressor().fit(
            truth[calibration] - predictions[calibration]
        )
        actual = truth[evaluation]
        predicted = predictions[evaluation]

        def measure(confidence: float):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                intervals = regressor.predict_int(predicted, confidence=confidence)
            if not np.isfinite(intervals).all():
                return None
            inside = (intervals[:, 0] <= actual) & (actual <= intervals[:, 1])
            return float(inside.mean()), intervals

        chosen = measure(self.confidence)
        if chosen is None:
            raise ReportError(
                f"The calibration part holds {calibration.size} rows, too few for "
                f"confidence {self.confidence}: every interval would be unbounded. "
                "Lower the confidence or raise the calibration fraction."
            )
        coverage, intervals = chosen
        widths = intervals[:, 1] - intervals[:, 0]
        table = measures_table(
            [
                ["Confidence", self.confidence],
                ["Empirical coverage", round(coverage, 4)],
                ["Mean interval width", round(float(widths.mean()), 4)],
                ["Median interval width", round(float(np.median(widths)), 4)],
                ["Calibration rows", int(calibration.size)],
                ["Evaluation rows", int(evaluation.size)],
            ],
            "Prediction intervals",
        )

        inside = (intervals[:, 0] <= actual) & (actual <= intervals[:, 1])
        scatter = go.Figure()
        low = float(min(actual.min(), predicted.min()))
        high = float(max(actual.max(), predicted.max()))
        scatter.add_trace(
            go.Scatter(
                x=[low, high],
                y=[low, high],
                mode="lines",
                name="Perfect prediction",
                line={"dash": "dash", "width": 1, "color": "#9e9e9e"},
                hoverinfo="skip",
            )
        )
        for name, members, color in (
            ("Inside the interval", inside, "#66bb6a"),
            ("Outside the interval", ~inside, "#ef5350"),
        ):
            scatter.add_trace(
                go.Scatter(
                    x=actual[members].tolist(),
                    y=predicted[members].tolist(),
                    mode="markers",
                    name=name,
                    marker={"size": 6, "color": color},
                    error_y={
                        "type": "data",
                        "symmetric": False,
                        "array": (intervals[members, 1] - predicted[members]).tolist(),
                        "arrayminus": (
                            predicted[members] - intervals[members, 0]
                        ).tolist(),
                        "thickness": 1,
                    },
                )
            )
        scatter.update_layout(
            title=f"Prediction intervals at confidence {self.confidence}",
            xaxis_title="Actual",
            yaxis_title="Predicted",
            margin={"l": 20, "r": 20, "t": 50, "b": 40},
        )

        levels, coverages, mean_widths = [], [], []
        for level in confidence_grid():
            point = measure(float(level))
            if point is not None:
                levels.append(float(level))
                coverages.append(round(point[0], 4))
                mean_widths.append(
                    round(float((point[1][:, 1] - point[1][:, 0]).mean()), 4)
                )
        artifacts = [
            table,
            PlotlyArtifact(payload=scatter, title="Intervals on the evaluation rows"),
        ]
        if levels:
            figure = coverage_figure(
                levels, coverages, mean_widths, "Mean interval width"
            )
            artifacts.append(PlotlyArtifact(payload=figure, title="Coverage curve"))
        return artifacts
