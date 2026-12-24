# Phase 7 | Logistic Regression evaluation

The model identified **19 of 47 departures** on the 294-record internal holdout. It missed 28 and incorrectly flagged 13 of 247 stayers. The fictional IBM snapshot contains no forecast horizon. These scores do not justify decisions about employees.

## How the cutoff was chosen

1. Use the Phase 6 logistic configuration. Clone the full pipeline so each fit learns its preprocessing anew. The same 1,176 training examples were previously used for model selection.
2. Generate probabilities on the validation portion of each of five stratified training folds. Compare original scores against sigmoid calibration, with four inner folds for fitting the calibrator. Lower mean squared probability error (Brier score) wins. Original scored 0.09259 versus 0.09429 for sigmoid, so retain original.
3. Predict departure at or above the cutoff that maximizes pooled training out-of-fold F1. F1 gives equal emphasis to precision and recall. Prefer a higher cutoff on exact ties. The result was 0.40880690880698256, with tuning F1 of 0.6113. No business cost ratio was supplied.
4. Fit on the training partition and store the probability model and decision rule together. Evaluate the chosen rule and fixed 0.50 reference from one holdout score vector. Do not retune on these results.

| Cutoff | Accuracy | Leaver precision | Leaver recall | Leaver F1 | Detected | False alarms |
|---|---:|---:|---:|---:|---:|---:|
| 0.50 | 86.73% | 68.18% | 31.91% | 0.435 | 15 | 7 |
| 0.4088 | 86.05% | 59.38% | 40.43% | 0.481 | 19 | 13 |

![Confusion matrices](../reports/figures/confusion_matrix.png)

ROC-AUC was 0.7958, average precision 0.5742 and Brier score 0.1005. A constant score gives average precision of 0.1599 here. Always predicting stay would achieve 84.01% accuracy and zero leaver recall. With just 47 positives, one extra detection changes recall by 2.13 percentage points. The calibration plot uses eight similarly sized groups.

## Interpretation

[Grouped permutation importance](../reports/figures/feature_importance.png) measures the decrease in validation average precision when one field is shuffled. The implementation permutes the field's entire additive logistic contribution, keeping one-hot columns together. This matches permuting the original field for the current independent per-column transformations and linear classifier. Revisit this method if adding interactions or a different model. Repeat ten times per fold, then average. Fold standard deviations measure variability, not statistical confidence.

Total working years (0.163 AP decrease), overtime (0.162) and job role (0.100) were the largest contributors. Correlated features can substitute for one another. Importance gives neither causal direction nor individual explanations. No fairness or external validation claim is made. Phase 4 explored all records before the split. Future versions need fresh validation data.

## Reproduce and reuse

Use the [Phase 6 environment and local artifacts](model_training.md). Run from the project root. The first command rebuilds evaluation outputs, the second renders charts from saved aggregates only.

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.evaluate
.\.venv\Scripts\python.exe -m src.evaluation.report
.\.venv\Scripts\python.exe -m pytest -q tests
```

Open `reports/exports/evaluation_report.html`. For Phase 8, use the trusted local `saved_models/evaluated_logistic.joblib` bundle with the same package versions. Pass the 27 named features to the bundled model's predict_proba, then compare the probability for class 1 with the full-precision policy threshold. The estimator's default predict method does not apply this custom cutoff. This binary rule does not define three risk bands.
