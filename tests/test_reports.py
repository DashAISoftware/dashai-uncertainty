import json

import numpy as np
import pytest

from DashAI.back.core.artifacts import normalize_artifacts
from DashAI.back.reports.base_report import ReportError

from dashai_uncertainty.calibration_curve import CalibrationCurve
from dashai_uncertainty.calibration_metrics import ExpectedCalibrationError
from dashai_uncertainty.conformal_reports import (
    ConformalIntervals,
    ConformalPredictionSets,
)


def calibrated_classifier(n_rows, n_classes, seed=0):
    rng = np.random.default_rng(seed)
    probabilities = rng.dirichlet(np.full(n_classes, 0.5), n_rows)
    labels = np.array([rng.choice(n_classes, p=row) for row in probabilities])
    return labels, probabilities


def noisy_regressor(n_rows, seed=0):
    rng = np.random.default_rng(seed)
    truth = rng.normal(10.0, 3.0, n_rows)
    return truth, truth + rng.normal(0.0, 1.0, n_rows)


def table_rows(artifact):
    assert artifact.type == "table"
    return {row[0]: row[1] for row in artifact.payload.rows}


def figure(artifact):
    assert artifact.type == "plotly"
    return json.loads(artifact.payload)


def assert_serializable(artifacts):
    json.dumps(normalize_artifacts(artifacts), allow_nan=False)


def coverage_tolerance(confidence, n_rows):
    return 4 * np.sqrt(confidence * (1 - confidence) / n_rows) + 1 / n_rows


def test_binary_calibration_curve_draws_the_positive_class():
    labels, probabilities = calibrated_classifier(400, 2)

    artifacts = CalibrationCurve().compute(labels, probabilities, ["no", "yes"])

    assert [artifact.type for artifact in artifacts] == ["plotly", "plotly", "table"]
    names = [trace["name"] for trace in figure(artifacts[0])["data"]]
    assert names == ["Perfectly calibrated", "yes"]
    assert_serializable(artifacts)


def test_multiclass_calibration_curve_draws_the_top_label_and_each_class():
    labels, probabilities = calibrated_classifier(400, 3)

    artifacts = CalibrationCurve().compute(labels, probabilities, ["a", "b", "c"])

    names = [trace["name"] for trace in figure(artifacts[0])["data"]]
    assert names == ["Perfectly calibrated", "Top label", "a", "b", "c"]


def test_calibration_table_agrees_with_the_metrics(label_dataset):
    labels, probabilities = calibrated_classifier(500, 3, seed=3)

    rows = table_rows(
        CalibrationCurve(n_bins=15).compute(labels, probabilities, None)[2]
    )

    expected = ExpectedCalibrationError.score(label_dataset(labels), probabilities)
    assert rows["Expected calibration error (15 uniform bins)"] == round(expected, 4)
    assert rows["Rows"] == 500
    assert (
        rows["Maximum calibration error"]
        >= rows["Expected calibration error (15 uniform bins)"]
    )


def test_quantile_bins_hold_the_same_number_of_rows():
    labels, probabilities = calibrated_classifier(400, 2)

    diagram = figure(
        CalibrationCurve(n_bins=4, strategy="quantile").compute(
            labels, probabilities, None
        )[0]
    )

    curve = diagram["data"][1]
    assert len(curve["x"]) == 4
    positive = np.sort(probabilities[:, 1])
    assert curve["x"][0] == pytest.approx(positive[:100].mean())


def test_a_single_class_partition_has_no_calibration_curve():
    probabilities = np.tile([0.3, 0.7], (20, 1))

    with pytest.raises(ReportError):
        CalibrationCurve().compute(np.ones(20, dtype=int), probabilities, None)


@pytest.mark.parametrize("report", [CalibrationCurve, ConformalPredictionSets])
def test_hard_labels_are_refused_by_the_probability_reports(report):
    with pytest.raises(ReportError):
        report().compute(np.array([0, 1] * 20), np.array([0, 1] * 20), None)


@pytest.mark.parametrize("confidence", [0.8, 0.95])
def test_prediction_sets_reach_the_nominal_coverage(confidence):
    labels, probabilities = calibrated_classifier(4000, 3)

    artifacts = ConformalPredictionSets(confidence=confidence).compute(
        labels, probabilities, None
    )

    rows = table_rows(artifacts[0])
    assert rows["Evaluation rows"] == 2000
    assert abs(rows["Empirical coverage"] - confidence) <= coverage_tolerance(
        confidence, 2000
    )
    assert 0 <= rows["Empty sets"] <= 1 - rows["Single class sets"]
    assert_serializable(artifacts)


def test_prediction_set_coverage_curve_spans_the_confidence_grid():
    labels, probabilities = calibrated_classifier(400, 3)

    curve = figure(ConformalPredictionSets().compute(labels, probabilities, None)[1])

    coverage = curve["data"][1]
    assert coverage["x"][0] == 0.5
    assert coverage["x"][-1] == 0.99
    assert np.all(np.diff(curve["data"][2]["y"]) >= 0)


@pytest.mark.parametrize("confidence", [0.8, 0.95])
def test_intervals_reach_the_nominal_coverage(confidence):
    truth, predictions = noisy_regressor(4000)

    artifacts = ConformalIntervals(confidence=confidence).compute(
        truth, predictions, None
    )

    rows = table_rows(artifacts[0])
    assert abs(rows["Empirical coverage"] - confidence) <= coverage_tolerance(
        confidence, 2000
    )
    assert rows["Mean interval width"] == pytest.approx(
        2 * 1.0 * {0.8: 1.2816, 0.95: 1.96}[confidence], rel=0.1
    )
    assert len(artifacts) == 3
    assert_serializable(artifacts)


def test_intervals_drop_confidence_levels_the_calibration_part_cannot_bound():
    truth, predictions = noisy_regressor(40)

    artifacts = ConformalIntervals(confidence=0.9).compute(truth, predictions, None)

    levels = figure(artifacts[2])["data"][1]["x"]
    assert max(levels) <= 1 - 1 / 21
    assert_serializable(artifacts)


def test_a_confidence_the_calibration_part_cannot_bound_is_refused():
    truth, predictions = noisy_regressor(40)

    with pytest.raises(ReportError, match="too few for confidence"):
        ConformalIntervals(confidence=0.96).compute(truth, predictions, None)


def test_intervals_refuse_a_probability_matrix():
    labels, probabilities = calibrated_classifier(40, 2)

    with pytest.raises(ReportError):
        ConformalIntervals().compute(labels, probabilities, None)


def test_twenty_rows_split_into_ten_calibration_and_ten_evaluation_rows():
    labels, probabilities = calibrated_classifier(20, 2)

    artifacts = ConformalPredictionSets(confidence=0.8).compute(
        labels, probabilities, None
    )

    rows = table_rows(artifacts[0])
    assert (rows["Calibration rows"], rows["Evaluation rows"]) == (10, 10)


def test_nineteen_rows_leave_a_part_below_ten_and_are_refused():
    labels, probabilities = calibrated_classifier(19, 2)

    with pytest.raises(ReportError, match="at least 10"):
        ConformalPredictionSets(confidence=0.8).compute(labels, probabilities, None)


def test_the_random_state_fixes_the_split():
    truth, predictions = noisy_regressor(200)

    first = ConformalIntervals(random_state=7).compute(truth, predictions, None)
    again = ConformalIntervals(random_state=7).compute(truth, predictions, None)
    other = ConformalIntervals(random_state=8).compute(truth, predictions, None)

    assert first[0].payload == again[0].payload
    assert first[0].payload != other[0].payload
