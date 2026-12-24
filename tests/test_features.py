"""Exercise split, imputation and fold isolation without the employee CSV."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.data_processing.data_validator import EXPECTED
from src.data_processing.features import (
    AUDIT, CATEGORICAL, CONSTANTS, FEATURES, ID, NUMERIC, ORDERED, TARGET,
    build_model_pipeline, build_preprocessor, split_data,
)


def sample():
    df = pd.DataFrame(1, index=range(50), columns=sorted(EXPECTED))
    for name in CATEGORICAL:
        df[name] = "A"
    df[ID] = np.arange(1, 51)
    df[TARGET] = np.where(df[ID] % 5 == 0, "Yes", "No")
    df["MonthlyIncome"] = np.arange(500, 550)
    return df


def test_schema_and_split():
    assert len(FEATURES) == len(set(FEATURES)) == 27
    assert set(FEATURES) == EXPECTED - {TARGET, ID, *AUDIT, *CONSTANTS}
    df = sample()
    df["LeakedAnswer"] = df[TARGET]
    split = split_data(df)
    train, test, y, target = split
    assert list(train) == list(test) == FEATURES
    assert set(train.index).isdisjoint(test.index)
    assert train.index.equals(y.index) and test.index.equals(target.index)
    assert (len(y), len(target), y.sum(), target.sum()) == (40, 10, 8, 2)
    for first, second in zip(split, split_data(df.iloc[::-1])):
        assert first.equals(second)


@pytest.mark.parametrize("field,value", [(ID, 2), (ID, None), (TARGET, "Unknown"),
                                          (TARGET, None)])
def test_invalid_id_or_label(field, value):
    data = sample()
    data.loc[0, field] = value
    with pytest.raises(ValueError):
        split_data(data)


def test_missing_values_and_held_out_categories():
    train, test, _, _ = split_data(sample())
    train.loc[train.index[0], ["MonthlyIncome", "JobSatisfaction", "JobRole"]] = np.nan
    test["JobRole"] = "Unseen role"
    test["MonthlyIncome"] = 10**8
    test.loc[test.index[0], ["MonthlyIncome", "JobSatisfaction", "OverTime"]] = np.nan
    prep = build_preprocessor()
    a = prep.fit_transform(train)
    b = prep.transform(test)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert a.shape[1] == b.shape[1] == len(prep.get_feature_names_out())
    assert not any("Unseen role" in name for name in prep.get_feature_names_out())
    assert np.allclose(a[:, :len(NUMERIC + ORDERED)].mean(axis=0), 0)
    numeric = prep["columns"].named_transformers_["numeric"]
    index = NUMERIC.index("MonthlyIncome")
    median = train.MonthlyIncome.median()
    assert numeric["fill"].statistics_[index] == median
    assert numeric["scale"].mean_[index] == pytest.approx(train.MonthlyIncome.fillna(median).mean())
    assert np.allclose(prep.transform(test[test.columns[::-1]]), b)


def test_cv_fits_each_fold_separately():
    train, _, labels, _ = split_data(sample())
    folds = list(StratifiedKFold(4).split(train, labels))
    pipeline = build_model_pipeline(DummyClassifier())
    results = cross_validate(clone(pipeline), train, labels, cv=folds,
                             return_estimator=True, error_score="raise")
    for (indices, _), fitted in zip(folds, results["estimator"]):
        scaler = fitted["prepare"]["columns"].named_transformers_["numeric"]["scale"]
        assert scaler.n_samples_seen_ == len(indices)
        assert scaler.mean_[NUMERIC.index("MonthlyIncome")] == pytest.approx(
            train.iloc[indices].MonthlyIncome.mean()
        )


def test_invalid_scale():
    data = sample()[FEATURES]
    data["Education"] = 9
    with pytest.raises(ValueError, match="Education"):
        build_preprocessor().fit(data)
