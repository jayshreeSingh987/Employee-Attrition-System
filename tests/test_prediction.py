"""Synthetic profiles only. No local model binary is needed for unit tests."""

import json

import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.linear_model import LogisticRegression

from src.data_processing.features import FEATURES, build_model_pipeline
from dashboard.explanations import profile_table
from src.prediction.predict import DEMO, read_csv, unique_fields
from src.prediction.predictor import (
    contributions, load_bundle, predict_batch, predict_one, risk_band, validate_profiles,
)

EXAMPLE = json.loads(DEMO.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def bundle():
    cases = read_csv(DEMO.with_name("demo_profiles.csv"))
    model = build_model_pipeline(LogisticRegression()).fit(cases, [0, 1, 1])
    return {"model": model, "features": FEATURES, "versions": {"sklearn": sklearn.__version__},
            "policy": {"method": "original", "threshold": .41, "positive_label": 1}}


def test_three_bands_and_exact_cutoffs():
    assert [risk_band(v, .41) for v in [0, .19999, .20, .40999, .41, 1]] == [
        "Low", "Low", "Medium", "Medium", "High", "High"]
    with pytest.raises(ValueError):
        risk_band(float("nan"), .41)


def test_api_order_and_direct_model_parity(bundle):
    rows = read_csv(DEMO.with_name("demo_profiles.csv"))
    out = predict_batch(rows[FEATURES[::-1]], bundle)
    one = predict_one({**EXAMPLE, "OverTime": " no "}, bundle)
    assert one["probability"] == pytest.approx(out.probability.iloc[0])
    assert out.record_number.tolist() == [1, 2, 3]
    assert np.allclose(out.probability, bundle["model"].predict_proba(rows)[:, 1])
    assert (out.predicted_attrition.eq("Yes") == out.probability.ge(.41)).all()
    assert not set(FEATURES).intersection(out.columns)


@pytest.mark.parametrize("field,value", [
    ("OverTime", "sometimes"), ("MonthlyIncome", ""), ("DistanceFromHome", -1),
    ("JobLevel", 6), ("YearsAtCompany", 25), ("YearsInCurrentRole", 7),
    ("TotalWorkingYears", 3.5), ("DailyRate", np.inf), ("JobRole", None),
])
def test_bad_second_row_identified(field, value, bundle):
    rows = pd.DataFrame([EXAMPLE, {**EXAMPLE, field: value}])
    with pytest.raises(ValueError, match=r"record numbers \[2\]"):
        predict_batch(rows, bundle)


def test_disallow_extra_missing_duplicate_fields(bundle):
    data = pd.DataFrame([EXAMPLE])
    for frame in (data.assign(Attrition="No"), data.assign(Age=30),
                  data.drop(columns="OverTime"), pd.concat([data, data], axis=1)):
        with pytest.raises(ValueError):
            predict_batch(frame, bundle)
    with pytest.raises(ValueError):
        unique_fields([("OverTime", "Yes"), ("OverTime", "No")])


def test_explanations_reconstruct_probability(bundle):
    model = bundle["model"]
    data = validate_profiles(read_csv(DEMO.with_name("demo_profiles.csv")), model)
    base, terms = contributions(model, data)
    assert list(terms) == FEATURES
    assert np.allclose(1 / (1 + np.exp(-base - terms.sum(axis=1))),
                       model.predict_proba(data)[:, 1])
    assert terms.iloc[0].drop("OverTime").equals(terms.iloc[1].drop("OverTime"))


def test_profile_breakdown(bundle):
    for profile in read_csv(DEMO.with_name("demo_profiles.csv")).to_dict("records"):
        baseline, table = profile_table(profile, bundle)
        effects = table["Log-odds change"]
        assert len(table) == len(FEATURES) and table.Feature.is_unique
        assert effects.abs().is_monotonic_decreasing
        assert table.loc[table.Feature == "Overtime", "Input"].item() == profile["OverTime"]
        result = predict_one(profile, bundle)
        assert 1 / (1 + np.exp(-baseline - effects.sum())) == pytest.approx(result["probability"])
        assert effects.iloc[0] == pytest.approx(result["log_odds_change_1"])


def test_bad_csv_width(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="record 1"):
        read_csv(path)


def test_incompatible_bundle(monkeypatch, bundle):
    monkeypatch.setattr("joblib.load", lambda path: {**bundle, "features": []})
    with pytest.raises(ValueError, match="Incompatible"):
        load_bundle()
