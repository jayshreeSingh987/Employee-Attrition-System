# Canopy | Employee attrition dashboard

Open the Employee-Attrition-System folder in VS Code. Run this in the PowerShell terminal from the project root.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [Canopy on this laptop](http://127.0.0.1:8501). Use the upper-left arrow to show navigation on a narrow screen. Keep the terminal open. Press Ctrl+C in the server terminal to stop. If port 8501 is occupied, start the app with an additional `--server.port 8502` and visit that port instead.

## A two-minute walkthrough

1. **Overview** shows 1,470 fictional employees and 237 departures. Filter to Sales to see 446 records and 20.63% attrition. Download the summary for the selected group.
2. **Employee data** lets you search by job role or ID, filter the recorded outcome and download matching records. Upload a UTF-8 CSV with the 35 original fields, examine the quality checks and choose Use accepted rows. The session copy can be cleared. The app does not rewrite the source CSV or train a new model.
3. **Attrition insights** compares nine dimensions. Select Overtime to compare shares within groups. Small samples can produce large swings. The snapshot has no observation period.
4. **Individual prediction** has four tabs for 27 inputs. Try Standard schedule and With overtime. The scores for those two fictional profiles are 4.84% and 22.91%. Changing one input illustrates model sensitivity only.
5. **Batch prediction** accepts the 27-column template under examples/demo_profiles.csv. Uploads must exclude names, IDs, demographics and outcomes. CSV uploads are limited to 5 MB and 10,000 rows. A malformed prediction row stops that batch. Results follow input order.
6. **Model performance** shows the original holdout results, even when using an uploaded snapshot. Switch cutoffs to compare recall and false alarms. The evaluated model missed 28 of 47 leavers. The lower 20% band is illustrative.
7. **Reports** separates an active snapshot CSV from the original HTML and CSV evidence. Open downloaded HTML files locally.

## Setup on another Windows computer

Extract the entire local ZIP into a new directory, open that directory in VS Code and use Python 3.12. Use the trusted model bundle only with matching versions.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The local ZIP includes the fictional sample and fitted model. The Git repository omits datasets, generated exports and model binaries. For a fresh Git clone follow [EDA](eda.md), [training](model_training.md) and [evaluation](evaluation.md) to recreate them.

## Phase 11 | Explain a prediction

In **Individual prediction**, select **Standard schedule** and scroll to **What shaped this score?** The eight bars show the largest changes by absolute size. Hover to see each input. Expand **Inspect all 27 contributions** to see the full table or download it as CSV. Under **Batch prediction**, use **Explain record number** to inspect a row in the original input order, starting at 1.

Try switching from **Standard schedule** to **With overtime**. Only the overtime input differs between these built-in profiles. With the Phase 7 model, the score changes from 4.84% to 22.91%. This shows how the model responds to that input. It cannot predict what would happen if a real schedule changed.

The reference uses training means for scaled fields and equal weights across learned categories for each categorical field. Each contribution is the fitted coefficient times the difference from that reference, summed over encoded columns belonging to the same input. Add the reference log-odds once to all 27 contributions, then apply the logistic function to recover the score. The CSV repeats the reference for convenience. Use its first value only.

In **Model performance**, switch **Feature importance** between the top ten and all 27 fields. For each validation fold, the evaluation shuffles one field at a time and measures the drop in average precision. The bars show mean drops and the lines show variation across folds. Large drops indicate reliance on a feature across many examples. They give no direction for an individual prediction. Session uploads do not retrain the model or update this ranking.

## PDF reports

Open **Reports** to download the one-page executive summary or three-page HR analytics report. Both use the whole active snapshot, including accepted rows from a fictional upload. The longer report adds job role, satisfaction, tenure, experience and monthly income. The original model results stay separate.

For a subset, choose **Overview**, select a department and schedule, then click **Filtered summary · PDF**. The footer records your selection. Each group rate divides departures by the number of employees in that group. The overtime gap subtracts the rate without overtime from the rate with overtime. It is omitted if either group is missing.

The dashboard builds PDFs in memory. To regenerate both sample files in `reports/exports` from the cleaned IBM CSV, run `.\.venv\Scripts\python.exe -m src.reports` from the project root.

## Scope

Local portfolio demonstration for fictional data from the [IBM example](https://github.com/IBM/employee-attrition-aif360). The app binds to the loopback interface and has no sign-in or access controls. Keep it local. Do not use real personnel data or make employment decisions with these estimates. Only trusted local Joblib artifacts should be loaded. The app accepts CSV uploads only.
