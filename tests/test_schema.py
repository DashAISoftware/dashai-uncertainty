import pytest
from pydantic import ValidationError

from DashAI.back.core.schema_fields import SEARCH_DTYPE_KEY
from DashAI.back.core.schema_fields.utils import schema_placeholder_defaults

from dashai_uncertainty.calibration_curve import CalibrationCurve
from dashai_uncertainty.conformal_reports import (
    ConformalIntervals,
    ConformalPredictionSets,
)

REPORTS = [CalibrationCurve, ConformalPredictionSets, ConformalIntervals]

DEFAULTS = {
    CalibrationCurve: {"n_bins": 5, "strategy": "uniform"},
    ConformalPredictionSets: {
        "confidence": 0.95,
        "calibration_fraction": 0.5,
        "random_state": 0,
    },
    ConformalIntervals: {
        "confidence": 0.95,
        "calibration_fraction": 0.5,
        "random_state": 0,
    },
}

REJECTED = [
    (CalibrationCurve, "n_bins", 1),
    (CalibrationCurve, "n_bins", 51),
    (CalibrationCurve, "strategy", "kmeans"),
    (ConformalIntervals, "confidence", 0.0),
    (ConformalIntervals, "confidence", 1.0),
    (ConformalIntervals, "calibration_fraction", 0.09),
    (ConformalIntervals, "calibration_fraction", 0.91),
    (ConformalIntervals, "random_state", -1),
]

ACCEPTED = [
    (CalibrationCurve, "n_bins", 2),
    (CalibrationCurve, "n_bins", 50),
    (CalibrationCurve, "strategy", "quantile"),
    (ConformalIntervals, "confidence", 0.001),
    (ConformalIntervals, "confidence", 0.999),
    (ConformalIntervals, "calibration_fraction", 0.1),
    (ConformalIntervals, "calibration_fraction", 0.9),
]


@pytest.mark.parametrize("cls", REPORTS)
def test_placeholders_are_the_defaults_and_validate(cls):
    defaults = schema_placeholder_defaults(cls)
    assert defaults == DEFAULTS[cls]
    assert cls.SCHEMA.model_validate(defaults).model_dump() == DEFAULTS[cls]


@pytest.mark.parametrize("cls", REPORTS)
def test_a_report_built_without_parameters_uses_the_defaults(cls):
    report = cls()
    for name, value in DEFAULTS[cls].items():
        assert getattr(report, name) == value


def test_stored_parameters_override_the_defaults_and_unknown_ones_are_ignored():
    report = ConformalPredictionSets(confidence=0.8, legacy_option=True)
    assert report.confidence == 0.8
    assert report.calibration_fraction == 0.5


@pytest.mark.parametrize(("cls", "field", "value"), REJECTED)
def test_values_past_the_bounds_are_rejected(cls, field, value):
    with pytest.raises(ValidationError):
        cls(**{field: value})


@pytest.mark.parametrize(("cls", "field", "value"), ACCEPTED)
def test_values_on_the_bounds_are_accepted(cls, field, value):
    assert getattr(cls(**{field: value}), field) == value


@pytest.mark.parametrize(
    ("cls", "labels"),
    [
        (CalibrationCurve, ["Bins", "Strategy"]),
        (ConformalIntervals, ["Confidence", "Calibration fraction", "Random state"]),
    ],
)
def test_the_form_shows_the_declared_labels(cls, labels):
    properties = cls.get_schema()["properties"].values()
    assert [prop["title"].en for prop in properties] == labels


@pytest.mark.parametrize("cls", REPORTS)
def test_no_report_parameter_is_offered_to_the_optimizer(cls):
    for prop in cls.get_schema()["properties"].values():
        assert SEARCH_DTYPE_KEY not in prop
