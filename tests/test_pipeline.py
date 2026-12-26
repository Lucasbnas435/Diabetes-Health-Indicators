"""Tests of the properties that keep the evaluation honest."""

import json

import numpy as np
import pandas as pd
import pytest

from diabetes_risk.audit import splits
from diabetes_risk.config import FEATURES, MODELS, TARGET
from diabetes_risk.data import load_raw, load_split, validate
from diabetes_risk.evaluate import best_f1_threshold, recall_threshold, threshold_metrics
from diabetes_risk.features import ENGINEERED, add_features
from diabetes_risk.finalize import choose, choose_features
from diabetes_risk.predict import predict


@pytest.fixture(scope="module")
def split():
    return load_split()


def test_split_partitions_the_dataset(split):
    X_train, X_test, y_train, y_test = split
    assert not set(X_train.index) & set(X_test.index)
    assert len(X_train) + len(X_test) == len(load_raw())
    assert X_train.index.equals(y_train.index) and X_test.index.equals(y_test.index)


def test_split_keeps_natural_prevalence_in_both_parts(split):
    _, _, y_train, y_test = split
    base = load_raw()[TARGET].mean()
    assert y_train.mean() == pytest.approx(base, abs=1e-4)
    assert y_test.mean() == pytest.approx(base, abs=1e-4)


def test_target_is_not_a_feature(split):
    assert TARGET not in FEATURES
    assert TARGET not in add_features(split[0]).columns


def test_features_are_row_wise(split):
    """A row's features must not depend on which other rows are present."""
    X = split[0].head(500)
    alone = pd.concat([add_features(X.iloc[[i]]) for i in range(20)])
    pd.testing.assert_frame_equal(alone, add_features(X).head(20))
    assert set(ENGINEERED) == set(add_features(X).columns) - set(FEATURES)


def test_audit_reproduces_the_original_leak():
    """Oversampling before splitting shares respondents; splitting first does not."""
    s = splits()
    Xt, Xe, _, ye = s["leaky"]
    train_rows = pd.MultiIndex.from_frame(Xt.drop_duplicates())
    shared = pd.MultiIndex.from_frame(Xe[ye == 1]).isin(train_rows).mean()
    assert shared > 0.95
    assert s["honest"][3].mean() < 0.2  # test part keeps the natural prevalence


def test_thresholds():
    y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.35, 0.4, 0.6, 0.7, 0.9])
    assert threshold_metrics(y, p, recall_threshold(y, p, 0.75))["recall"] == 0.75
    best = threshold_metrics(y, p, best_f1_threshold(y, p))["f1"]
    assert best == max(threshold_metrics(y, p, t)["f1"] for t in p)


def test_ensemble_needs_a_relevant_gain():
    scores = dict.fromkeys(
        ["logistic_regression", "decision_tree", "random_forest", "xgboost"], 0.40
    ) | {"lightgbm": 0.430}
    assert choose(scores | {"ensemble": 0.431}) == "lightgbm"
    assert choose(scores | {"ensemble": 0.440}) == "ensemble"


def test_engineered_features_need_a_clear_gain():
    assert choose_features(raw=0.436, engineered=0.4365) == "raw"
    assert choose_features(raw=0.400, engineered=0.4100) == "engineered"


@pytest.mark.parametrize("change", [{"BMI": 500}, {"HighBP": 2}, {"Age": None}])
def test_validation_rejects_bad_input(split, change):
    with pytest.raises(ValueError):
        validate(split[0].head(3).assign(**change), require_target=False)


def test_validation_rejects_missing_column(split):
    with pytest.raises(ValueError, match="BMI"):
        validate(split[0].head(3).drop(columns="BMI"), require_target=False)


def test_predict_matches_reported_metrics(split):
    """The saved model must reproduce the published test results."""
    _, X_test, _, y_test = split
    scored = predict(X_test)
    metadata = json.loads((MODELS / "metadata.json").read_text(encoding="utf-8"))
    final = json.loads(
        (MODELS.parent / "docs" / "results" / "final.json").read_text(encoding="utf-8")
    )
    reported = final["models"][metadata["champion"]]
    for point in ("balanced", "screening"):
        got = threshold_metrics(y_test, scored["probability"], metadata["thresholds"][point])
        assert got["confusion"] == reported[point]["confusion"]
