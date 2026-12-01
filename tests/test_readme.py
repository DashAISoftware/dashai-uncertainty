from pathlib import Path

import pytest

from dashai_uncertainty.calibration_curve import CalibrationCurve
from dashai_uncertainty.calibration_metrics import (
    BrierScore,
    ExpectedCalibrationError,
)
from dashai_uncertainty.conformal_reports import (
    ConformalIntervals,
    ConformalPredictionSets,
)

README = Path(__file__).resolve().parents[1] / "README.md"
REPORTS = [CalibrationCurve, ConformalPredictionSets, ConformalIntervals]
METRICS = [BrierScore, ExpectedCalibrationError]
TYPES = {"integer": "integer", "number": "float"}


def section(title, level="##"):
    text = README.read_text(encoding="utf-8")
    body = text.split(f"\n{level} {title}\n", 1)[1]
    return body.split(f"\n{level} ", 1)[0].split("\n## ", 1)[0]


def parameter_rows(component):
    rows = {}
    for line in section(component, "###").splitlines():
        if line.startswith("| `"):
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            rows[cells[0].strip("`")] = cells[1:]
    return rows


def number(value):
    return str(int(value)) if float(value).is_integer() else str(value)


def expected_cells(prop):
    if "enum" in prop:
        allowed = ", ".join(f"`{value}`" for value in prop["enum"])
        return ["choice", f"`{prop['placeholder']}`", allowed]
    if "exclusiveMinimum" in prop:
        low = number(prop["exclusiveMinimum"])
        high = number(prop["exclusiveMaximum"])
        allowed = f"between {low} and {high}, exclusive"
    elif "maximum" in prop:
        allowed = f"{number(prop['minimum'])} to {number(prop['maximum'])}"
    else:
        allowed = f"at least {number(prop['minimum'])}"
    return [TYPES[prop["type"]], number(prop["placeholder"]), allowed]


@pytest.mark.parametrize("cls", REPORTS)
def test_parameter_table_lists_the_schema_fields_in_order(cls):
    assert list(parameter_rows(cls.__name__)) == list(cls.get_schema()["properties"])


@pytest.mark.parametrize("cls", REPORTS)
def test_parameter_table_matches_the_schema(cls):
    rows = parameter_rows(cls.__name__)
    for name, prop in cls.get_schema()["properties"].items():
        assert rows[name][:3] == expected_cells(prop), name
        assert prop["description"].en.startswith(rows[name][3]), name


@pytest.mark.parametrize("cls", METRICS)
def test_metrics_are_listed_without_parameters(cls):
    text = section(cls.__name__, "###")
    assert "No parameters." in text
    assert "| `" not in text


def test_owner_sections_come_in_order():
    text = README.read_text(encoding="utf-8")
    titles = [line for line in text.splitlines() if line.startswith("## ")]
    owner = [t for t in titles if t in {"## References", "## Parameters", "## License"}]
    assert owner == ["## References", "## Parameters", "## License"]
    assert titles[-1] == "## License"
