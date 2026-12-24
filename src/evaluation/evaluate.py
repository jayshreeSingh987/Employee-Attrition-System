"""Phase 7: freeze probability method and threshold before holdout scoring."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    average_precision_score, brier_score_loss, classification_report, confusion_matrix,
    precision_recall_curve, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.data_processing.data_loader import PROJECT_ROOT, load_data
from src.data_processing.features import CATEGORICAL, FEATURES, NUMERIC, ORDERED, SEED, split_data
from src.models.train import make_folds


def choose_threshold(y, probabilities):
    """Maximize training OOF F1, preferring the higher cutoff on ties."""
    if set(y) != {0, 1} or not np.isfinite(probabilities).all():
        raise ValueError("Expected both classes and finite probabilities")
    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2*p*r, p+r, out=np.zeros_like(p), where=p+r > 0)
    best = np.flatnonzero(f1 == f1.max())[-1]
    return float(thresholds[best]), float(f1[best])


def fit_policy(base, x, y):
    """All decisions are made using training data only."""
    folds = make_folds(x, y)
    inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
    options = {
        "original": clone(base),
        "sigmoid": CalibratedClassifierCV(clone(base), method="sigmoid",
                                           cv=inner, ensemble=False),
    }
    scores, brier = {}, {}
    for name, candidate in options.items():
        scores[name] = cross_val_predict(candidate, x, y, cv=folds,
                                         method="predict_proba")[:, 1]
        brier[name] = float(brier_score_loss(y, scores[name]))
    method = min(brier, key=brier.get)
    threshold, f1 = choose_threshold(y, scores[method])
    policy = {"method": method, "threshold": threshold, "oof_f1": f1,
              "training_oof_brier": brier, "positive_label": 1,
              "rule": "predict 1 when probability >= threshold"}
    return options[method].fit(x, y), policy


def explain(base, x, y, repeats=10):
    """Shuffle whole input fields in validation folds of the base logistic model.

    A logistic score is the sum of field contributions plus an intercept.
    Permuting each contribution is equivalent to permuting the corresponding
    raw field because Phase 5 transforms each input independently.
    """
    rng = np.random.default_rng(SEED)
    drops = {field: [] for field in FEATURES}
    for fit, valid in make_folds(x, y):
        model = clone(base).fit(x.iloc[fit], y.iloc[fit])
        sample, truth = x.iloc[valid], y.iloc[valid]
        matrix = model["prepare"].transform(sample)
        weights = model["model"].coef_[0]
        logits = model.decision_function(sample)
        original = average_precision_score(truth, logits)
        enc = model["prepare"]["columns"].named_transformers_["category"]["encode"]
        widths = [1] * len(NUMERIC + ORDERED) + [len(c) for c in enc.categories_]
        start = 0
        for field, width in zip(FEATURES, widths):
            block = slice(start, start + width)
            term = matrix[:, block] @ weights[block]
            shuffled = [average_precision_score(truth, logits - term + rng.permutation(term))
                        for _ in range(repeats)]
            drops[field].append(original - np.mean(shuffled))
            start += width
        if start != len(weights):
            raise ValueError("Unexpected encoding layout")
    return pd.DataFrame([
        {"feature": field, "mean_ap_drop": np.mean(values), "fold_sd": np.std(values)}
        for field, values in drops.items()
    ]).sort_values("mean_ap_drop", ascending=False)


def metrics(y, scores, threshold):
    predicted = (np.asarray(scores) >= threshold).astype(int)
    table = classification_report(y, predicted, labels=[0, 1], target_names=["Stayed", "Left"],
                                  output_dict=True, zero_division=0)
    return {
        "threshold": threshold, "accuracy": table["accuracy"],
        "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
        "classification": table,
    }


def evaluate(y, probability, policy):
    """Fixed-cutoff comparison from one set of holdout probabilities."""
    return {
        "records": len(y), "positives": int(y.sum()),
        "roc_auc": roc_auc_score(y, probability),
        "average_precision": average_precision_score(y, probability),
        "brier": brier_score_loss(y, probability),
        "default": metrics(y, probability, 0.5),
        "selected": metrics(y, probability, policy["threshold"]),
    }


def main(root: Path = PROJECT_ROOT):
    models = root / "saved_models"
    exports = root / "reports/exports"
    exports.mkdir(parents=True, exist_ok=True)
    meta = json.loads((models / "selection.json").read_text(encoding="utf-8"))
    if (meta["selected"] != "logistic_regression" or meta["features"] != FEATURES
            or meta["seed"] != SEED or meta["versions"]["sklearn"] != sklearn.__version__):
        raise ValueError("Expected matching Phase 6 logistic pipeline and environment")
    data = load_data(root / "data/processed/employee_attrition_clean.csv")
    x, holdout, y, truth = split_data(data)
    if len(x) != meta["training_rows"] or y.sum() != meta["positives"]:
        raise ValueError("Phase 6 training counts changed")
    # Use only the trusted, locally trained artifact. Clone discards fitted state.
    base = joblib.load(models / "logistic_regression.joblib")
    if any(base.get_params()[k] != v for k, v in meta["best_params"][meta["selected"]].items()):
        raise ValueError("Saved model parameters do not match selection.json")
    final, policy = fit_policy(base, x, y)
    print(json.dumps(policy, indent=2), flush=True)
    importance = explain(base, x, y)
    importance.to_csv(exports / "feature_importance.csv", index=False)
    bundle = {"model": final, "policy": policy, "features": FEATURES, "versions": meta["versions"]}
    path = models / "evaluated_logistic.joblib"
    joblib.dump(bundle, path, compress=3)
    restored = joblib.load(path)
    np.testing.assert_allclose(final.predict_proba(x), restored["model"].predict_proba(x))
    (models / "decision_policy.json").write_text(json.dumps(policy, indent=2), encoding="utf-8")

    probabilities = restored["model"].predict_proba(holdout)[:, 1]
    result = evaluate(truth, probabilities, policy)
    result["policy"] = policy
    (exports / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    report = result["selected"]["classification"]
    pd.DataFrame({k: v for k, v in report.items() if isinstance(v, dict)}).T.to_csv(
        exports / "classification_report.csv", index_label="class")
    fpr, tpr, _ = roc_curve(truth, probabilities)
    precision, recall, _ = precision_recall_curve(truth, probabilities)
    pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(exports / "roc_curve.csv", index=False)
    pd.DataFrame({"recall": recall, "precision": precision}).to_csv(
        exports / "precision_recall_curve.csv", index=False)
    # Equal-count bins keep high-score groups from becoming too small.
    bins = np.array_split(np.argsort(probabilities), min(8, len(truth)))
    pd.DataFrame([{"count": len(idx), "predicted": probabilities[idx].mean(),
                   "observed": truth.iloc[idx].mean()} for idx in bins]).to_csv(
        exports / "reliability.csv", index=False)
    print(json.dumps(result, indent=2))
    print(importance.head(8).to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Evaluation failed: {error}") from error
