"""Check validation decisions and output semantics on synthetic data."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from src.data_processing.features import CATEGORICAL, FEATURES, build_model_pipeline
from src.evaluation.evaluate import choose_threshold, evaluate, explain, fit_policy, metrics


def example():
    y = pd.Series([0, 0, 0, 1] * 20)
    x = pd.DataFrame(1, index=y.index, columns=FEATURES)
    for field in CATEGORICAL:
        x[field] = "A"
    x["JobRole"] = np.where(y == 1, "B", "A")
    return build_model_pipeline(LogisticRegression()), x, y


def test_threshold_matches_brute_force():
    scores = np.array([.05, .08, .15, .26, .26, .32, .49])
    y = np.array([0, 0, 1, 0, 1, 1, 1])
    cutoff, score = choose_threshold(y, scores)
    assert (score, cutoff) == pytest.approx(max((f1_score(y, scores >= c), c) for c in scores))


def test_invalid_scores():
    with pytest.raises(ValueError):
        choose_threshold([0, 1], [np.nan, .9])


def test_matrix_order_and_ties():
    result = metrics([0, 0, 1, 1, 1], [.1, .4, .3, .4, .9], .4)
    assert result["confusion_matrix"] == [[1, 1], [1, 2]]
    assert result["classification"]["Left"]["recall"] == pytest.approx(2/3)


def test_policy_uses_lower_training_error():
    base, x, y = example()
    final, policy = fit_policy(base, x, y)
    losses = policy["training_oof_brier"]
    assert policy["method"] == min(losses, key=losses.get)
    assert 0 < policy["threshold"] <= 1
    assert np.allclose(final.predict_proba(x).sum(axis=1), 1)


def test_grouped_importance():
    base, x, y = example()
    importance = explain(base, x, y, repeats=2).set_index("feature")
    assert set(importance.index) == set(FEATURES)
    assert importance.mean_ap_drop.idxmax() == "JobRole"
    assert importance.at["MonthlyIncome", "mean_ap_drop"] == pytest.approx(0)


def test_evaluation_keeps_threshold_fixed():
    policy = {"threshold": .2}
    result = evaluate(np.array([0, 0, 1, 1]), np.array([.1, .2, .4, .7]), policy)
    assert result["selected"]["threshold"] == .2
    assert result["default"]["threshold"] == .5
    assert result["roc_auc"] == 1
    assert result["selected"]["confusion_matrix"] == [[1, 1], [0, 2]]
