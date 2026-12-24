"""Run python -m src.prediction.predict --help for examples."""

import argparse
import csv
import json
from pathlib import Path

import pandas as pd

from src.data_processing.data_loader import PROJECT_ROOT
from src.data_processing.data_validator import LABELS, SCALES
from src.data_processing.features import FEATURES
from src.prediction.predictor import load_bundle, predict_batch, predict_one

DEMO = PROJECT_ROOT / "examples/demo_profile.json"


def unique_fields(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return dict(pairs)


def read_csv(path):
    """Reject malformed rows instead of silently shifting fields."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        headers = [v.strip() for v in next(reader, [])]
        rows = []
        for number, row in enumerate(reader, 1):
            if len(row) != len(headers):
                raise ValueError(f"Wrong number of fields in record {number}")
            rows.append(row)
    return pd.DataFrame(rows, columns=headers)


def manual_entry():
    profile = json.loads(DEMO.read_text(encoding="utf-8"))
    print("Fictional demo. Press Enter to keep the displayed value.")
    for field in FEATURES:
        if field in LABELS:
            print("Options:", " / ".join(sorted(LABELS[field])))
        elif field in SCALES:
            print("Allowed range:", *SCALES[field])
        answer = input(f"{field} [{profile[field]}]: ").strip()
        if answer:
            profile[field] = answer
    return profile


def main():
    parser = argparse.ArgumentParser(description="IBM fictional attrition demo")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--single", type=Path, help="One JSON profile (default: example)")
    source.add_argument("--interactive", action="store_true", help="Enter one profile")
    source.add_argument("--batch", type=Path, help="CSV with the 27 input fields")
    parser.add_argument("--output", type=Path, help="New CSV file; never replaces an existing file")
    args = parser.parse_args()
    try:
        bundle = load_bundle()
        if args.batch:
            results = predict_batch(read_csv(args.batch), bundle)
        else:
            profile = manual_entry() if args.interactive else json.loads(
                (args.single or DEMO).read_text(encoding="utf-8-sig"),
                object_pairs_hook=unique_fields)
            if not isinstance(profile, dict):
                raise ValueError("Expected one JSON object")
            results = pd.DataFrame([predict_one(profile, bundle)])

        if args.output:
            if args.output.suffix.lower() != ".csv":
                raise ValueError("Choose a .csv output file")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            results.to_csv(args.output, index=False, encoding="utf-8-sig", mode="x")
            print("Saved:", args.output)
        print("Fictional snapshot only. No forecast period or employment use.")
        print(f"Scored {len(results)} profile(s). Displaying up to 10.")
        print(results.iloc[:10, :4].to_string(index=False, formatters={"probability": "{:.2%}".format}))
        if len(results) == 1:
            row = results.iloc[0]
            print("Largest contributions vs synthetic reference (log-odds, not percentages):")
            for i in range(1, 4):
                print(f"{row[f'factor_{i}']}: {row[f'log_odds_change_{i}']:+.3f}")
    except (ValueError, OSError, csv.Error, EOFError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
