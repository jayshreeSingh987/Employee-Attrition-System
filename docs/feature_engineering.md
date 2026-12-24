# Phase 5 | From an employee record to model inputs

The task is to classify the recorded Attrition label in IBM's fictional HR snapshot. Yes maps to 1, No to 0. The snapshot has no departure timestamp or forecast horizon. It cannot support a claim such as “will leave in the next 90 days”.

## Run in Windows PowerShell

Open the project root in VS Code. With the Phase 3 cleaned data present, run:

```powershell
.\.venv\Scripts\python.exe -m src.data_processing.features
.\.venv\Scripts\python.exe -m pytest -q tests
```

If the cleaned CSV is missing, follow [the preparation instructions](eda.md#reproduce-from-the-project-root). The command writes an aggregate report to `reports/exports/feature_report.json`. The report includes column names, not employee records. An invalid ID, label or required field causes an error. Fix the source or review the flagged records before rerunning. Never invent a missing label.

## Reproducible split

Sort the cleaned file by EmployeeNumber, validate one record per employee and split with seed 42. Stratification keeps the fraction of leavers similar on each side. IDs remain available as row indexes for alignment and audit checks only. With the same data and environment, rerunning the function reproduces the partition even if the CSV order changes.

| Partition | Employees | Left | Stayed | Share who left |
|---|---:|---:|---:|---:|
| Training (80%) | 1,176 | 190 | 986 | 16.16% |
| Test (20%) | 294 | 47 | 247 | 15.99% |

There are zero shared IDs. Use the training partition for model choice, threshold selection, class weighting, calibration and tuning. Preserve the 294 test examples for final scoring. Only 47 are positive, so one additional missed leaver changes recall by about 2.13 percentage points.

## How 35 fields become 45 inputs

Start with the [data dictionary](data_dictionary.md). Exclude the target, employee ID and three constants (EmployeeCount, Over18, StandardHours). Reserve Age, Gender and MaritalStatus for aggregate audits. Other fields may act as proxies, so this exclusion does not establish fairness.

| Input family | Count | Training operation | Output |
|---|---:|---|---:|
| Numeric | 13 | Fill missing values with each column's median and standardize | 13 |
| Ordered codes | 9 | Fill with the most frequent valid code and standardize | 9 |
| Unordered categories | 5 | Fill with the most frequent label and one-hot encode | 23 |

Example: Department becomes three indicator columns for HR, Research & Development and Sales. A Sales record has a 1 in the Sales indicator and zeros in the other two. A new category gives an all-zero block. Monitor unknown categories during prediction. The number of indicators may differ across folds.

Scaling subtracts the training mean and divides by the training standard deviation. Treating satisfaction as a number assumes equal steps between scores in linear models. Check that assumption in a future training-only comparison. Phase 3 flags incomplete rows for review, so the current cleaned CSV contains no gaps. The imputation path was exercised with synthetic missing values. It never recovers quarantined rows automatically.

## Phase 6 integration

Use the functions in `src/data_processing/features.py`. Call `split_data(data)` on a cleaned DataFrame to get X_train, X_test, y_train and y_test. Pass a fresh `build_model_pipeline(classifier)` to cross-validation with X_train and y_train. Each fold learns its own medians, category vocabulary and scaling parameters. The Phase 5 transformation run only checks dimensions and finite values. Its fitted objects are discarded. Save the final fitted pipeline together with the chosen classifier in Phase 6.

## Limits of the exercise

Phase 4 explored all records before splitting. This is an internal holdout, not an independent external test. No features were selected by ranking whole-sample correlations. Confirm when income, raises, ratings and other inputs become available before considering a time-based use case. The data cannot establish that each value predates a departure. This portfolio exercise provides no basis for decisions about individual employees.
