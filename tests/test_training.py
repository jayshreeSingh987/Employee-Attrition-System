"""Training tests use synthetic examples only."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import ParameterGrid

from src.data_processing.features import CATEGORICAL, FEATURES
from src.models import train


def fixture_data():
    x = pd.DataFrame(1, index=range(50), columns=FEATURES)
    y = pd.Series([0, 1, 0, 0, 0] * 10)
    for col in CATEGORICAL:
        x[col] = "Same"
    x["MonthlyIncome"] = np.arange(1000, 1050)
    return x, y


def test_common_folds_are_disjoint_and_stratified():
    x, y = fixture_data()
    folds = train.make_folds(x, y)
    for fit, valid in folds:
        assert not set(fit) & set(valid)
        assert y.iloc[valid].sum() == 2
    assert sorted(np.concatenate([v for _, v in folds])) == list(range(50))


def test_misaligned_or_rare_labels_rejected():
    x, y = fixture_data()
    with pytest.raises(ValueError):
        train.make_folds(x, y.iloc[::-1])
    with pytest.raises(ValueError):
        train.make_folds(x, y * 0)


def test_search_refits_highest_average_precision():
    x, y = fixture_data()
    classifier, grid = train.candidates()["logistic_regression"]
    key = next(k for k in grid if k != "model__class_weight")
    pipeline, rows = train.tune("logistic_regression", classifier,
                                {key: grid[key][:2]}, x, y, train.make_folds(x, y))
    assert len(rows) == 2 and "model__class_weight" in grid
    best, = [r for r in rows if r["family_best"]]
    assert best[train.PRIMARY] == max(r[train.PRIMARY] for r in rows)
    assert pipeline["model"].classes_.tolist() == [0, 1]
    assert pipeline["prepare"]["columns"].named_transformers_["numeric"]["scale"].n_samples_seen_ == 50


def test_holdout_is_not_passed_to_search(monkeypatch, tmp_path):
    x, y = fixture_data()
    monkeypatch.setattr(train, "load_data", lambda path: None)
    monkeypatch.setattr(train, "split_data", lambda data: (x, object(), y, object()))
    monkeypatch.setattr(train, "fit_models", lambda a, b, root: (a is x, b is y))
    assert train.main(tmp_path) == (True, True)


def test_all_grid_keys_are_valid():
    for estimator, grid in train.candidates().values():
        pipeline = train.build_model_pipeline(estimator)
        for params in ParameterGrid(grid):
            pipeline.set_params(**params)
