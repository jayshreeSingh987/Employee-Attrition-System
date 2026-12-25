# Canopy | Portfolio and interview guide

[Project overview](../README.md) · [Dashboard walkthrough](dashboard.md) · [Evaluation](evaluation.md)

## Résumé

**Canopy | Employee Attrition Analysis and Prediction**

Python, pandas, scikit-learn, Streamlit, Plotly, ReportLab, pytest

- Built a seven-page dashboard to explore 1,470 fictional employee records across nine dimensions and export filtered CSV and PDF summaries.
- Compared four classifiers against a baseline using five-fold stratified cross-validation. Logistic regression achieved 0.796 ROC-AUC and 0.574 average precision on a 294-record internal holdout.
- Explained individual scores with 27 feature contributions and visualized model reliance using permutation importance. Tested the scoring pipeline, input validation and dashboard interactions.

For an analyst application, lead with department rates and the reporting workflow. For a data science application, lead with model selection, threshold trade-offs and limitations. Use only claims you can demonstrate and explain your use of coding assistance honestly.

## A 45-second introduction

> I built Canopy to explore two questions. Where did departures concentrate in a fictional workforce, and how well could a model distinguish leavers from stayers? Sales had the highest departure rate, but Research and Development had the most departures because it was much larger. I compared four classifiers with a baseline and chose logistic regression using cross-validation. On the internal holdout it caught 19 of 47 departures. I show the 28 misses alongside the score so a viewer understands the limits of the model. The dashboard also lets a viewer inspect how each input contributed to a fictional profile's score.

## A two-minute live demo

| Time | Action | Talking point |
| --- | --- | --- |
| 0:00 | Open Overview with all records | 237 of 1,470 records show departures. The data has no annual time window. |
| 0:20 | Filter to Sales | 92 of 446 left. Explain why a rate and a count answer different questions. |
| 0:40 | Open Individual prediction and compare Standard schedule with With overtime | The score moves from 4.84% to 22.91%. Only overtime changed. This illustrates model sensitivity. |
| 1:05 | Open Model performance and change the threshold | The chosen cutoff detects four extra departures at the cost of six more false alarms. |
| 1:35 | Open Reports and download Executive summary | The report uses the entire active snapshot. Use Overview for a filtered export. |

If the dashboard is unavailable, walk through the [overview](screenshots/overview.png), [score explanation](screenshots/explanation.png) and [confusion matrices](../reports/figures/confusion_matrix.png).

## Technical interview and viva questions

**1. How did you calculate attrition?**

I divided rows labeled Yes by all records in the selected group. For Sales, 92 divided by 446 gives 20.63%. The sample lacks dates, so this is a snapshot share.

**2. What data checks happen before modeling?**

The cleaner checks the schema, labels, ranges and time relationships. It removes exact duplicate copies and separates problematic records for review. For example, years in a role cannot exceed years at the company.

**3. Why use only 27 of 35 fields?**

I excluded the target, the employee identifier, three constants and three audit attributes (age, gender and marital status). Other inputs may still act as proxies. Removing fields alone cannot establish fairness.

**4. How did you limit leakage?**

I used a stratified 80/20 split and fitted preprocessing inside each training fold. The full snapshot had already been explored, so the holdout provides internal evidence. A new independent sample would give stronger evidence.

**5. Why use stratification?**

Only 16.12% of the records are departures. Stratification keeps roughly that share in each split, making comparisons less sensitive to uneven class counts.

**6. Why logistic regression?**

Its mean validation average precision was 0.632, ahead of gradient boosting at 0.612, random forest at 0.560 and the decision tree at 0.382. These are point estimates on one dataset. I also get an exact additive explanation in log-odds.

**7. Why can accuracy mislead here?**

Predicting stay for everyone gives 247 correct answers out of 294, or 84.01% accuracy, while finding zero departures.

**8. What do precision and recall mean in this example?**

Of 32 flagged records, 19 were departures, so precision was 59.38%. Of 47 actual departures, 19 were flagged, so recall was 40.43%.

**9. How did you choose the threshold?**

I maximized F1 using out-of-fold training scores. The cutoff of about 0.409 caught 19 departures with 13 false alarms on the holdout. At 0.50 it caught 15 with seven false alarms. F1 was an illustrative choice because costs were unspecified.

**10. What does average precision measure?**

It summarizes precision as recall increases along the ranked scores. A constant score gets about 0.160 on this holdout. The fitted model scored 0.574.

**11. What is the difference between the two explanation charts?**

Permutation importance measures how much validation performance changes when a field is shuffled. A local contribution measures how a profile differs from a synthetic reference in log-odds. The reference plus all contributions recovers the model's log-odds.

**12. Does overtime cause departures?**

The observed rates were 30.53% with overtime and 10.44% without. Role, tenure and other factors may differ between these groups. The snapshot cannot establish causation.

**13. How did you check calibration?**

I compared squared probability error on training-fold predictions. Original scores had a slightly lower Brier score than sigmoid calibration, so I kept the original model. The holdout Brier score was 0.1005.

**14. Would you deploy this for real employee decisions?**

No. The data is fictional, the observation window is unknown and the model missed most departures. A real study would need a defined forecast horizon, appropriate governance, prospective evaluation and subgroup error analysis. This project is a local educational demonstration.
