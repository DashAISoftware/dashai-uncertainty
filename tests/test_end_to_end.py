import json

import pytest

from DashAI.back.core.enums.metrics import SplitEnum

from dashai_uncertainty.calibration_curve import CalibrationCurve
from dashai_uncertainty.calibration_metrics import (
    BrierScore,
    ExpectedCalibrationError,
)
from dashai_uncertainty.conformal_reports import (
    ConformalIntervals,
    ConformalPredictionSets,
)


def report_inputs(run):
    model = run["model"]
    y_pred = model.predict(run["x_test"])
    y_true = (
        model.prepare_output(run["y_test"], is_fit=False).to_pandas().to_numpy().ravel()
    )
    return y_true, y_pred


def test_a_trained_classifier_scores_both_metrics_through_the_model(
    breast_cancer_run,
):
    model = breast_cancer_run["model"]
    model.test_metrics = [BrierScore, ExpectedCalibrationError]

    scores = model.compute_metrics(
        SplitEnum.TEST, breast_cancer_run["x_test"], breast_cancer_run["y_test"]
    )

    assert set(scores) == {"BrierScore", "ExpectedCalibrationError"}
    assert 0 < scores["BrierScore"] < 0.1
    assert 0 < scores["ExpectedCalibrationError"] < 0.1


def test_classification_reports_run_on_a_trained_classifier(breast_cancer_run):
    y_true, y_pred = report_inputs(breast_cancer_run)
    names = breast_cancer_run["class_names"]

    curve = CalibrationCurve().compute(y_true, y_pred, names)
    sets = ConformalPredictionSets(confidence=0.9).compute(y_true, y_pred, names)

    assert names == ["benign", "malignant"]
    assert json.loads(curve[0].payload)["data"][1]["name"] == "malignant"
    assert curve[2].payload.rows[-1] == ["Rows", len(y_true)]
    coverage = dict(sets[0].payload.rows)["Empirical coverage"]
    assert coverage == pytest.approx(0.9, abs=0.1)


def test_conformal_intervals_run_on_a_trained_regressor(diabetes_run):
    y_true, y_pred = report_inputs(diabetes_run)

    artifacts = ConformalIntervals().compute(y_true, y_pred, None)

    rows = dict(artifacts[0].payload.rows)
    assert rows["Evaluation rows"] + rows["Calibration rows"] == len(y_true)
    assert rows["Empirical coverage"] == pytest.approx(0.95, abs=0.06)
