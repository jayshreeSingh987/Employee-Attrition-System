"""Score fictional profiles with the evaluated Phase 7 logistic pipeline."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.data_processing.data_loader import PROJECT_ROOT
from src.data_processing.data_validator import LABELS, SCALES, TIME_RULES
from src.data_processing.features import CATEGORICAL, FEATURES, NUMERIC, ORDERED

# Display convention only. The upper boundary always comes from Phase 7.
MEDIUM = 0.20


def load_bundle(root: Path = PROJECT_ROOT):
    """Load only the trusted local artifact produced by src.evaluation.evaluate."""
    bundle = joblib.load(root / "saved_models/evaluated_logistic.joblib")
    policy = bundle["policy"]
    model = bundle["model"]
    if (bundle["features"] != FEATURES or policy["method"] != "original"
            or policy["positive_label"] != 1 or list(model.classes_) != [0, 1]
            or not MEDIUM < policy["threshold"] < 1
            or bundle["versions"]["sklearn"] != sklearn.__version__
            or not hasattr(model["model"], "coef_")):
        raise ValueError("Incompatible artifact. Check the Phase 7 model and environment.")
    return bundle


def validate_profiles(frame, model):
    """Normalize spelling, check the schema and reject invalid rows before scoring."""
    if frame.empty or not frame.columns.is_unique:
        raise ValueError("Supply at least one profile with unique column names.")
    missing = sorted(set(FEATURES) - set(frame))
    extra = sorted(set(frame) - set(FEATURES))
    if missing or extra:
        raise ValueError(f"Missing fields: {missing}. Unexpected fields: {extra}.")
    data = frame[FEATURES].reset_index(drop=True).copy()
    errors = []

    def check(mask, issue):
        positions = np.flatnonzero(np.asarray(mask.fillna(True))) + 1
        if len(positions):
            errors.append(f"{issue} (record numbers {positions[:5].tolist()}, total {len(positions)})")

    encoder = model["prepare"]["columns"].named_transformers_["category"]["encode"]
    for field, known in zip(CATEGORICAL, encoder.categories_):
        choices = {v.casefold(): v for v in known if v in LABELS[field]}
        text = data[field].astype("string").str.strip().str.casefold()
        data[field] = text.map(choices)
        check(data[field].isna(), f"Missing or unknown {field}")

    for field in NUMERIC + ORDERED:
        text = data[field].astype("string").str.strip()
        number = pd.to_numeric(text, errors="coerce")
        low, high = SCALES.get(field, (0, 2**53 - 1))
        valid = text.str.fullmatch(r"[0-9]+(?:\.0+)?") & number.between(low, high)
        check(~valid.fillna(False), f"Missing or invalid integer for {field}")
        data[field] = number
    if errors:
        raise ValueError("\n".join(errors))

    for short, long in TIME_RULES:
        if short in data and long in data:
            check(data[short] > data[long], f"{short} exceeds {long}")
    if errors:
        raise ValueError("\n".join(errors))
    return data


def risk_band(probability, threshold):
    if not 0 <= probability <= 1 or not MEDIUM < threshold < 1:
        raise ValueError("Invalid probability or threshold")
    if probability >= threshold:
        return "High"
    return "Medium" if probability >= MEDIUM else "Low"


def contributions(model, data):
    """Exact log-odds decomposition for this additive logistic model.

    Reference: training means for scaled fields and an equal mix of the
    learned levels within each one-hot field. The reference is synthetic.
    """
    matrix = model["prepare"].transform(data)
    classifier = model["model"]
    weights = classifier.coef_[0]
    reference = float(classifier.intercept_[0])
    start = len(NUMERIC + ORDERED)
    values = pd.DataFrame(matrix[:, :start] * weights[:start], columns=NUMERIC + ORDERED)
    encoder = model["prepare"]["columns"].named_transformers_["category"]["encode"]
    for field, levels in zip(CATEGORICAL, encoder.categories_):
        block = slice(start, start + len(levels))
        center = weights[block].mean()
        values[field] = matrix[:, block] @ weights[block] - center
        reference += center
        start += len(levels)
    if start != len(weights) or not np.allclose(
        reference + values.sum(axis=1), classifier.decision_function(matrix)
    ):
        raise ValueError("Explanation does not match the fitted model.")
    return float(reference), values


def predict_batch(frame, bundle):
    """Return an anonymous result per input row, preserving the original order."""
    model = bundle["model"]
    cutoff = bundle["policy"]["threshold"]
    data = validate_profiles(frame, model)
    scores = model.predict_proba(data)[:, 1]
    reference, effects = contributions(model, data)
    results = []
    for index, probability in enumerate(scores):
        effects_row = effects.iloc[index]
        row = {
            "record_number": index + 1,
            "probability": float(probability),
            "risk_band": risk_band(probability, cutoff),
            "predicted_attrition": "Yes" if probability >= cutoff else "No",
            "threshold": cutoff,
            "reference_log_odds": reference,
        }
        for rank, field in enumerate(effects_row.abs().nlargest(3).index, 1):
            row[f"factor_{rank}"] = field
            row[f"log_odds_change_{rank}"] = float(effects_row[field])
        results.append(row)
    return pd.DataFrame(results)


def predict_one(profile, bundle):
    """Single-profile API for the CLI and the future Streamlit page."""
    return predict_batch(pd.DataFrame([profile]), bundle).iloc[0].to_dict()
