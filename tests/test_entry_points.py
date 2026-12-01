from importlib.metadata import entry_points

import pytest

from DashAI.back.dependencies.registry.component_registry import ComponentRegistry
from DashAI.back.tasks.image_classification_task import ImageClassificationTask
from DashAI.back.tasks.regression_task import RegressionTask
from DashAI.back.tasks.tabular_classification_task import TabularClassificationTask
from DashAI.back.tasks.text_classification_task import TextClassificationTask

from dashai_uncertainty.calibration_curve import CalibrationCurve
from dashai_uncertainty.calibration_metrics import (
    BrierScore,
    ExpectedCalibrationError,
)
from dashai_uncertainty.conformal_reports import (
    ConformalIntervals,
    ConformalPredictionSets,
)

PACKAGE = "dashai_uncertainty"
COMPONENTS = [
    BrierScore,
    ExpectedCalibrationError,
    CalibrationCurve,
    ConformalPredictionSets,
    ConformalIntervals,
]
NAMES = {cls.__name__ for cls in COMPONENTS}
CLASSIFICATION_TASKS = {
    "TabularClassificationTask",
    "TextClassificationTask",
    "ImageClassificationTask",
}


def plugin_entry_points():
    return [
        point
        for point in entry_points(group="dashai.plugins")
        if point.value.startswith(f"{PACKAGE}.")
    ]


def test_entry_points_are_exactly_the_components():
    points = plugin_entry_points()
    assert sorted(point.name for point in points) == sorted(NAMES)


def test_each_entry_point_loads_its_class():
    for point in plugin_entry_points():
        assert point.load() in COMPONENTS
        assert point.load().__name__ == point.name


def test_startup_discovery_lists_each_component_once(tmp_path, monkeypatch):
    monkeypatch.setenv("DASHAI_LOCAL_PATH", str(tmp_path))
    from DashAI.back.initial_components import get_initial_components

    names = [component.__name__ for component in get_initial_components()]

    for name in NAMES:
        assert names.count(name) == 1
    assert "ConformalReport" not in names


def test_get_available_plugins_lists_the_components(tmp_path, monkeypatch):
    monkeypatch.setenv("DASHAI_LOCAL_PATH", str(tmp_path))
    from DashAI.back.plugins.utils import get_available_plugins

    plugins = [
        cls for cls in get_available_plugins() if cls.__module__.startswith(PACKAGE)
    ]

    assert sorted(cls.__name__ for cls in plugins) == sorted(NAMES)


@pytest.fixture(scope="module")
def registry():
    return ComponentRegistry(
        initial_components=[
            TabularClassificationTask,
            TextClassificationTask,
            ImageClassificationTask,
            RegressionTask,
            *COMPONENTS,
        ]
    )


def related_tasks(registry, name):
    return {
        item["name"]
        for item in registry.get_related_components(name)
        if item["type"] == "Task"
    }


@pytest.mark.parametrize("cls", [BrierScore, ExpectedCalibrationError])
def test_metrics_register_for_the_classification_tasks(registry, cls):
    entry = registry[cls.__name__]
    assert entry["type"] == "Metric"
    assert related_tasks(registry, cls.__name__) == CLASSIFICATION_TASKS
    assert entry["metadata"]["maximize"] is False


def test_only_the_brier_score_can_be_optimized(registry):
    assert registry["BrierScore"]["metadata"]["optimizable"] is True
    assert registry["ExpectedCalibrationError"]["metadata"]["optimizable"] is False


@pytest.mark.parametrize(
    ("cls", "tasks", "requires_probabilities"),
    [
        (CalibrationCurve, CLASSIFICATION_TASKS, True),
        (ConformalPredictionSets, CLASSIFICATION_TASKS, True),
        (ConformalIntervals, {"RegressionTask"}, False),
    ],
)
def test_reports_register_for_their_tasks(registry, cls, tasks, requires_probabilities):
    entry = registry[cls.__name__]
    assert entry["type"] == "Report"
    assert related_tasks(registry, cls.__name__) == tasks
    assert entry["metadata"]["requires_probabilities"] is requires_probabilities
    assert entry["schema"]["properties"]
