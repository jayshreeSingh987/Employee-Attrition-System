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

## PDF reports

Open **Reports** to download the one-page executive summary or three-page HR analytics report. Both use the whole active snapshot, including accepted rows from a fictional upload. The longer report adds job role, satisfaction, tenure, experience and monthly income. The original model results stay separate.

For a subset, choose **Overview**, select a department and schedule, then click **Filtered summary · PDF**. The footer records your selection. Each group rate divides departures by the number of employees in that group. The overtime gap subtracts the rate without overtime from the rate with overtime. It is omitted if either group is missing.

The dashboard builds PDFs in memory. To regenerate both sample files in `reports/exports` from the cleaned IBM CSV, run `.\.venv\Scripts\python.exe -m src.reports` from the project root.

## Scope

Local portfolio demonstration for fictional data from the [IBM example](https://github.com/IBM/employee-attrition-aif360). The app binds to the loopback interface and has no sign-in or access controls. Keep it local. Do not use real personnel data or make employment decisions with these estimates. Only trusted local Joblib artifacts should be loaded. The app accepts CSV uploads only.
