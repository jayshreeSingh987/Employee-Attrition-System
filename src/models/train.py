"""Tune classifiers using only the Phase 5 training partition."""

import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from src.data_processing.data_loader import PROJECT_ROOT, load_data
from src.data_processing.features import FEATURES, SEED, build_model_pipeline, split_data

FOLDS = 5
PRIMARY = "average_precision"
SCORING = {
    PRIMARY: "average_precision",
    "roc_auc": "roc_auc",
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
}


def candidates():
    """Small reproducible grids. All hyperparameters refer to the classifier step."""
    weights = [None, "balanced"]
    # Equivalent regularization strengths across scikit-learn versions.
    strength = ({"model__alpha": [100, 10, 1, 0.1]}
                if "alpha" in LogisticRegression().get_params()
                else {"model__C": [0.01, 0.1, 1, 10]})
    return {
        "baseline": (DummyClassifier(strategy="prior"), {}),
        "logistic_regression": (
            LogisticRegression(max_iter=2500, random_state=SEED),
            {**strength, "model__class_weight": weights},
        ),
        "decision_tree": (
            DecisionTreeClassifier(random_state=SEED),
            {"model__max_depth": [3, 6, None], "model__min_samples_leaf": [5, 20],
             "model__class_weight": weights},
        ),
        "random_forest": (
            RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=1),
            {"model__max_depth": [6, None], "model__min_samples_leaf": [1, 5],
             "model__class_weight": weights},
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(random_state=SEED),
            {"model__max_depth": [1, 2], "model__n_estimators": [60, 120],
             "model__learning_rate": [0.05, 0.1]},
        ),
    }


def make_folds(x, y):
    if not x.index.equals(y.index) or not x.index.is_unique:
        raise ValueError("Expected aligned features and labels with unique employee IDs")
    if set(y) != {0, 1} or y.value_counts().min() < FOLDS:
        raise ValueError("Need at least five examples of each class")
    splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    return list(splitter.split(x, y))


def tune(name, estimator, grid, x, y, folds):
    """Refit preprocessing in every fold, then refit the winner on training rows."""
    search = GridSearchCV(build_model_pipeline(estimator), grid, cv=folds,
                          scoring=SCORING, refit=PRIMARY, n_jobs=1, error_score="raise")
    search.fit(x, y)
    results = search.cv_results_
    rows = []
    for i, params in enumerate(results["params"]):
        row = {"model": name, "parameters": json.dumps(params, sort_keys=True),
               "family_best": i == search.best_index_}
        for metric in SCORING:
            row[metric] = results[f"mean_test_{metric}"][i]
        row["ap_std"] = results["std_test_average_precision"][i]
        for fold in range(len(folds)):
            row[f"ap_fold_{fold+1}"] = results[f"split{fold}_test_average_precision"][i]
        rows.append(row)
    return search.best_estimator_, rows


def fit_models(x, y, root: Path):
    folds = make_folds(x, y)
    exports = root / "reports/exports"
    models = root / "saved_models"
    exports.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    scores, fitted = [], {}
    for name, (estimator, grid) in candidates().items():
        model, rows = tune(name, estimator, grid, x, y, folds)
        scores.extend(rows)
        if name != "baseline":
            fitted[name] = model
        print(f"{name}: {len(rows)} settings, best AP {max(r[PRIMARY] for r in rows):.4f}",
              flush=True)

    trials = pd.DataFrame(scores)
    if not np.isfinite(trials[list(SCORING)]).all().all():
        raise ValueError("Non-finite validation scores")
    best = trials[trials.family_best].sort_values(PRIMARY, ascending=False, kind="stable")
    winner = best.loc[best.model != "baseline", "model"].iloc[0]
    for name, model in fitted.items():
        path = models / f"{name}.joblib"
        joblib.dump(model, path, compress=3)
        # Only deserialize artifacts just written by this run.
        probe = x.iloc[:12]
        np.testing.assert_allclose(joblib.load(path).predict_proba(probe),
                                   model.predict_proba(probe))
    trials.to_csv(exports / "cv_trials.csv", index=False)
    best.to_csv(exports / "model_comparison.csv", index=False)
    manifest = {
        "selected": winner, "artifact": f"saved_models/{winner}.joblib",
        "metric": PRIMARY, "folds": FOLDS, "seed": SEED,
        "training_rows": len(y), "positives": int(y.sum()),
        "features": FEATURES, "holdout_scored": False,
        "settings_excluding_baseline": len(scores) - 1,
        "best_params": {r.model: json.loads(r.parameters) for r in best.itertuples()},
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__,
                     "joblib": joblib.__version__},
    }
    (models / "selection.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                            encoding="utf-8")
    print(best[["model", *SCORING, "ap_std"]].round(5).to_string(index=False))
    print("Selected:", winner)
    return manifest


def main(root: Path = PROJECT_ROOT):
    data = load_data(root / "data/processed/employee_attrition_clean.csv")
    train, _, y_train, _ = split_data(data)
    return fit_models(train, y_train, root)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        raise SystemExit(f"Training failed: {error}") from error
