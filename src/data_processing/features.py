"""Stratified splitting and fold-safe preprocessing for the IBM snapshot."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.data_processing.data_loader import PROJECT_ROOT, load_data
from src.data_processing.data_validator import SCALES

SEED = 42
TEST_SIZE = 0.20
TARGET = "Attrition"
ID = "EmployeeNumber"
AUDIT = ["Age", "Gender", "MaritalStatus"]
CONSTANTS = ["EmployeeCount", "Over18", "StandardHours"]
NUMERIC = [
    "DailyRate", "DistanceFromHome", "HourlyRate", "MonthlyIncome", "MonthlyRate",
    "NumCompaniesWorked", "PercentSalaryHike", "TotalWorkingYears",
    "TrainingTimesLastYear", "YearsAtCompany", "YearsInCurrentRole",
    "YearsSinceLastPromotion", "YearsWithCurrManager",
]
ORDERED = list(SCALES)
CATEGORICAL = ["BusinessTravel", "Department", "EducationField", "JobRole", "OverTime"]
FEATURES = NUMERIC + ORDERED + CATEGORICAL


def split_data(data: pd.DataFrame):
    """Return X_train, X_test, y_train, y_test. The index is a join key only."""
    if not data.columns.is_unique:
        raise ValueError("Duplicate column names")
    missing = set([ID, TARGET, *FEATURES]) - set(data)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    ids = pd.to_numeric(data[ID], errors="coerce")
    if ids.isna().any() or not ids.is_unique or not ((ids > 0) & (ids % 1 == 0)).all():
        raise ValueError("Expected unique positive integer employee IDs.")
    # Sorting by ID keeps the split stable if the source file is reordered.
    frame = data.assign(EmployeeNumber=ids).set_index(ID).sort_index()
    labels = frame[TARGET].map({"Yes": 1, "No": 0})
    if labels.isna().any() or labels.nunique() != 2 or labels.value_counts().min() < 2:
        raise ValueError("Expected both Yes and No, at least twice each, without blanks.")
    split = train_test_split(frame[FEATURES], labels.astype(int), test_size=TEST_SIZE,
                             random_state=SEED, stratify=labels)
    if any(y.nunique() != 2 for y in split[2:]):
        raise ValueError("Too few examples to represent both classes in each partition.")
    return split


def normalize_inputs(frame):
    """Apply the same deterministic field selection and types at fit and prediction."""
    result = frame.loc[:, FEATURES].copy()
    for field in NUMERIC + ORDERED:
        values = pd.to_numeric(result[field], errors="raise").astype(float)
        low, high = SCALES.get(field, (0, np.inf))
        if (values.notna() & (~values.between(low, high) | (values % 1 != 0))).any():
            raise ValueError(f"Invalid value in {field}")
        result[field] = values
    for field in CATEGORICAL:
        text = result[field].astype("string").str.strip().replace("", pd.NA)
        result[field] = text.to_numpy(dtype=object, na_value=np.nan)
    return result


def build_preprocessor():
    """Return a NEW unfitted pipeline. Fit inside each training fold."""
    def scaled(strategy):
        return Pipeline([
            ("fill", SimpleImputer(strategy=strategy, keep_empty_features=True)),
            ("scale", StandardScaler()),
        ])

    categories = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    columns = ColumnTransformer([
        ("numeric", scaled("median"), NUMERIC),
        ("ordered", scaled("most_frequent"), ORDERED),
        ("category", categories, CATEGORICAL),
    ], remainder="drop")
    return Pipeline([
        ("normalize", FunctionTransformer(normalize_inputs, validate=False,
                                          feature_names_out="one-to-one")),
        ("columns", columns),
    ])


def build_model_pipeline(classifier):
    """Use this complete estimator for cross-validation on raw training features."""
    return Pipeline([("prepare", build_preprocessor()), ("model", classifier)])


def run(root: Path = PROJECT_ROOT):
    data = load_data(root / "data/processed/employee_attrition_clean.csv")
    train, test, y_train, y_test = split_data(data)
    prep = build_preprocessor()
    train_array = prep.fit_transform(train)
    test_array = prep.transform(test)
    names = prep.get_feature_names_out().tolist()
    if not train.index.intersection(test.index).empty:
        raise ValueError("Employee overlap across partitions")
    for array in (train_array, test_array):
        if array.shape[1] != len(names) or not np.isfinite(array).all():
            raise ValueError("Unexpected transformed shape or non-finite values")

    def counts(y):
        return {"rows": len(y), "left": int(y.sum()), "stayed": int((y == 0).sum()),
                "percent_left": round(100 * y.mean(), 2)}

    report = {
        "seed": SEED, "test_fraction": TEST_SIZE,
        "train": counts(y_train), "test": counts(y_test),
        "employee_overlap": 0, "raw_features": len(FEATURES),
        "transformed_features": len(names),
        "excluded": [ID, TARGET, *AUDIT, *CONSTANTS],
        "numeric": NUMERIC, "ordered": ORDERED, "categorical": CATEGORICAL,
        "transformed_names": names,
    }
    output = root / "reports/exports/feature_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    try:
        summary = run()
        print(json.dumps({k: v for k, v in summary.items() if k != "transformed_names"}, indent=2))
    except (OSError, ValueError) as error:
        raise SystemExit(f"Feature preparation failed: {error}") from error
