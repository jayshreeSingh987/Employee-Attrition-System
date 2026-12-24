# Phase 6 | Classifier selection

**Selected candidate: Logistic Regression.** On the IBM fictional employee snapshot, it ranked departures highest on average across five validation folds. Its advantage over Gradient Boosting was small (0.020 AP), and the best method varied by fold. These are tuning scores, not independent estimates of future performance.

## Reproduce in Windows PowerShell

From the project root, use the [Phase 5 setup](feature_engineering.md). After preparing the cleaned file, run:

```powershell
.\.venv\Scripts\python.exe -m src.models.train
.\.venv\Scripts\python.exe -m pytest -q tests
```

Rerunning training replaces the four fitted pipelines, selection metadata and two comparison files. It does not modify the employee CSV. The split requires the same cleaned snapshot and environment. Only load trusted local Joblib files with matching package versions.

## Method

1. Reuse the 80/20 split, seed 42. Training contains 190 leavers and 986 stayers. The 294 holdout records are excluded from fitting and scoring.
2. Split those 1,176 training records into five stratified folds. Each validation fold contains 38 departures. Fit imputation, scaling and encoding again on each fold's training rows.
3. Compare 36 hyperparameter settings (180 validation fits), plus a constant prior baseline. Consider balanced weights versus default weights for logistic regression and Decision Tree and Random Forest. Fit gradient boosting without class weighting. No synthetic oversampling.
4. Select by mean average precision (AP), which summarizes how well the model ranks leavers across recall levels. Higher is better. Refit each family's best pipeline on the full training partition.

## Mean validation results

| Model | AP | AP fold SD | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | .6320 | .0582 | .8373 | .8826 | .7331 | .4211 | .5344 |
| Gradient Boosting | .6124 | .0503 | .8226 | .8648 | .9011 | .2000 | .3162 |
| Random Forest | .5599 | .0618 | .7997 | .8673 | .8644 | .2211 | .3423 |
| Decision Tree | .3821 | .0386 | .7026 | .8384 | .4947 | .2895 | .3619 |
| Constant prior | .1616 | .0003 | .5000 | .8384 | 0 | 0 | 0 |

Precision, recall, F1 and accuracy use each classifier's default decision rule. Scores are averaged separately. Precision is reported as zero when no positives are predicted. AP fold SD measures variation across folds, not a confidence interval.

The baseline achieves 83.84% accuracy while flagging nobody. Logistic Regression identifies only 80 of 190 leavers across the validation folds at its default cutoff. Its top AP does not mean that its risk probabilities are calibrated. In Phase 7, investigate the precision/recall trade-off using training-only out-of-fold predictions, fix the threshold, then evaluate once on the holdout. Phase 4 explored the full dataset, so independent external validation would still be needed. No forecast horizon is supplied. Do not use this exercise for employment decisions.

## Local outputs

- `saved_models/selection.json` identifies the selected pipeline, versions, inputs and winning parameters.
- `saved_models/*.joblib` contains each classifier and its preprocessing together.
- `reports/exports/model_comparison.csv` contains one row per family and the baseline.
- `reports/exports/cv_trials.csv` contains every setting with five individual AP scores.

The project keeps model binaries and generated exports out of Git.
