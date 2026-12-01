import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from DashAI.back.dataloaders.classes.dashai_dataset import to_dashai_dataset
from DashAI.back.job.report_job import ReportJob
from DashAI.back.types.categorical import Categorical
from DashAI.back.types.value_types import Float, Integer


def _holdout(frame, rows, types):
    return to_dashai_dataset(frame.iloc[rows].reset_index(drop=True), types=types)


def _float_types(frame):
    return {column: Float(arrow_type=pa.float64()) for column in frame.columns}


@pytest.fixture
def label_dataset():
    def build(labels):
        frame = pd.DataFrame({"label": np.asarray(labels, dtype="int64")})
        return to_dashai_dataset(frame, types={"label": Integer(arrow_type=pa.int64())})

    return build


@pytest.fixture(scope="session")
def breast_cancer_run():
    from sklearn.datasets import load_breast_cancer

    from DashAI.back.models.scikit_learn.logistic_regression import (
        LogisticRegression,
    )

    data = load_breast_cancer(as_frame=True)
    features = data.data.astype("float64")
    features.columns = [column.replace(" ", "_") for column in features.columns]
    target = pd.DataFrame(
        {"diagnosis": np.where(data.target == 1, "benign", "malignant")}
    )
    feature_types = _float_types(features)
    target_types = {"diagnosis": Categorical(values=["benign", "malignant"])}
    order = np.random.default_rng(0).permutation(len(features))
    train, test = order[:369], order[369:]

    model = LogisticRegression(
        penalty="l2", tol=1e-4, C=1.0, max_iter=5000, class_weight=None
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.train(
            _holdout(features, train, feature_types),
            _holdout(target, train, target_types),
        )
    return {
        "model": model,
        "x_test": _holdout(features, test, feature_types),
        "y_test": _holdout(target, test, target_types),
        "class_names": ReportJob._class_names(model),
    }


@pytest.fixture(scope="session")
def diabetes_run():
    from sklearn.datasets import load_diabetes

    from DashAI.back.models.scikit_learn.linear_regression import LinearRegression

    data = load_diabetes(as_frame=True)
    features = data.data.astype("float64")
    target = pd.DataFrame({"progression": data.target.astype("float64")})
    feature_types = _float_types(features)
    target_types = _float_types(target)
    order = np.random.default_rng(0).permutation(len(features))
    train, test = order[:242], order[242:]

    model = LinearRegression()
    model.train(
        _holdout(features, train, feature_types),
        _holdout(target, train, target_types),
    )
    return {
        "model": model,
        "x_test": _holdout(features, test, feature_types),
        "y_test": _holdout(target, test, target_types),
    }
