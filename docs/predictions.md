# Phase 8 | Predict fictional profiles

This local demonstration uses the [Phase 7 Logistic Regression model](evaluation.md) and its fitted preprocessing. Scores describe how closely a profile matches the departure label in a fictional snapshot. There is no forecast horizon. The model missed 28 of 47 departures on the holdout. Do not use it for employment decisions.

## Try it in PowerShell

Run from the project root with the project's virtual environment. For a fresh copy, use Python 3.12 and the package versions in the included selection metadata. The Phase 7 bundle belongs at `saved_models/evaluated_logistic.joblib`. The Git repository intentionally excludes it. Rebuild it following the training and evaluation guides if necessary. Only load trusted Joblib files.

**1. See an example**

```powershell
.\.venv\Scripts\python.exe -m src.prediction.predict
```

**2. Enter one fictional profile**

```powershell
.\.venv\Scripts\python.exe -m src.prediction.predict --interactive
```

Press Enter to keep each displayed value. For a reusable example, copy the supplied JSON and edit the copy in VS Code. Use the following command with the path to your copy.

```powershell
.\.venv\Scripts\python.exe -m src.prediction.predict --single examples/demo_profile.json
```

**3. Score the three sample rows**

```powershell
.\.venv\Scripts\python.exe -m src.prediction.predict --batch examples/demo_profiles.csv --output reports/exports/my_predictions.csv
```

Choose a fresh filename each run. Omit --output for a console preview. Both single and batch modes can export CSV. The terminal shows up to ten results. The CSV contains all results in input order. Record 1 means the first data row after the header.

## Reading a result

- **Probability** is a decimal between 0 and 1. For example, 0.32 is 32%. The CLI formats the score as a percentage.
- **Low** is below 20%. **Medium** starts at 20% and ends just below the Phase 7 cutoff. **High** starts at the exact saved cutoff (about 40.88%). The lower boundary is an illustrative convention. Only the upper cutoff was tuned using training folds. Neither band guarantees an outcome.
- **Predicted attrition** is Yes for High and No otherwise. Band assignment uses the unrounded probability.
- **Factors** are the three largest absolute contributions to this profile's model score. Positive values increase log-odds, negative values decrease them. A contribution of +0.3 is not 30 percentage points. The reference uses training means for standardized features and equal weight for every learned category within a field. All 27 contributions plus the reference reconstruct the log-odds. Only the top three are exported. These are model associations, not causal effects.

## Input rules

Use exactly the 27 headers in the example, in any order. See the [data dictionary](data_dictionary.md). Never include names, IDs, demographic audit fields or the answer column. Supply nonnegative whole numbers within defined rating scales, valid category labels and consistent experience durations. Category case and outer spaces are normalized. Unknown, blank or invalid fields stop the entire export so mistakes can be corrected. The first five affected record numbers are shown per issue. File outputs contain row numbers instead of copied profile details.

The three examples are invented. Records 1 and 2 differ only in overtime. Record 3 also changes travel frequency, satisfaction and stock option level. Comparing these examples helps explain model sensitivity.

## For the dashboard

Use `load_bundle()` once, then `predict_one(profile, bundle)` or `predict_batch(frame, bundle)` from `src.prediction.predictor`. Never accept uploaded model binaries. Keep profile files under ignored local folders and avoid committing prediction results. Input checks establish schema consistency only. A valid combination may still be outside the population represented in training.
