"""Prepare a labelled snapshot for analysis without fitting model transformations."""

import json
from pathlib import Path

import pandas as pd

if __package__:
    from .data_loader import PROJECT_ROOT, load_data
    from .data_validator import EXPECTED, LABELS, validate_data
else:
    from data_loader import PROJECT_ROOT, load_data
    from data_validator import EXPECTED, LABELS, validate_data


def clean_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return accepted rows, review references and a summary. Keep raw unchanged."""
    if raw.empty or set(raw) != EXPECTED or not raw.columns.is_unique:
        raise ValueError("Expected a non-empty IBM snapshot with 35 unique fields.")

    data = raw.reset_index(drop=True).copy()
    changes = {}
    for field in data:
        original = data[field].astype("string")
        text = original.str.strip().replace("", pd.NA)
        if field in LABELS:
            lookup = {label.casefold(): label for label in LABELS[field]}
            text = text.str.casefold().map(lookup).fillna(text).astype("string")
        else:
            # Standardize whole-number strings without rounding fractional values.
            text = text.str.replace(r"^\+?(\d+)\.0+$", r"\1", regex=True)
        changed = (original.ne(text).fillna(False) | (original.isna() != text.isna()))
        if changed.any():
            changes[field] = int(changed.sum())
        data[field] = text

    issues = {}
    validate_data(data, issue_masks=issues)
    numeric = sorted(EXPECTED - set(LABELS))
    # Keep malformed tokens distinct so they don't collapse into a missing value.
    for field in numeric:
        tokens = data[field]
        integer = tokens.str.fullmatch(r"[+-]?[0-9]{1,18}").fillna(False)
        issues[f"Check integer: {field}"] = tokens.notna() & ~integer
        normalized = tokens.where(integer).astype("Int64").astype("string")
        data[field] = normalized.fillna(tokens)

    duplicate = data.duplicated()
    unique = data.loc[~duplicate]
    ids = unique["EmployeeNumber"]
    issues["Conflicting EmployeeNumber"] = ids.notna() & ids.duplicated(keep=False)

    # Keep a trace back to the source record without exporting personal values.
    reasons = pd.Series("", index=unique.index, dtype="string")
    for reason, mask in issues.items():
        flagged = mask.loc[unique.index].fillna(False)
        reasons.loc[flagged] += reason + "; "
    flagged = reasons[reasons != ""]
    review = pd.DataFrame({
        "record_number": flagged.index + 1,
        "reason": flagged.str.rstrip("; ").to_numpy(),
    })
    clean = unique.loc[reasons == ""].copy().reset_index(drop=True)
    clean[numeric] = clean[numeric].astype("int64")
    report = {
        "input_rows": len(raw),
        "normalized_cells_by_field": changes,
        "extra_copies_removed": int(duplicate.sum()),
        "rows_for_review": len(review),
        "clean_rows": len(clean),
        "clean_columns": len(clean.columns),
        "constant_columns": [key for key in clean if clean[key].nunique() == 1],
        "attrition_counts": clean["Attrition"].value_counts().to_dict(),
    }
    return clean, review, report


def run_pipeline(root: Path = PROJECT_ROOT) -> dict:
    """Rebuild the derived CSVs and aggregate report in ignored directories."""
    clean, review, report = clean_data(load_data(root / "data/raw/employee_attrition.csv"))
    processed = root / "data/processed"
    exports = root / "reports/exports"
    processed.mkdir(parents=True, exist_ok=True)
    exports.mkdir(parents=True, exist_ok=True)
    review.to_csv(processed / "records_for_review.csv", index=False)
    clean.to_csv(processed / "employee_attrition_clean.csv", index=False)
    (exports / "cleaning_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    try:
        print(json.dumps(run_pipeline(), indent=2))
    except (OSError, ValueError) as error:
        raise SystemExit(f"Cleaning failed: {error}") from error
