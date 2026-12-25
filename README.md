# Canopy | Employee Attrition Analysis and Prediction

Canopy is a local Streamlit dashboard for exploring departures in a fictional workforce. It compares group rates, scores fictional profiles and shows how individual inputs affect a logistic regression model.

[Dashboard guide](docs/dashboard.md) · [Model evaluation](docs/evaluation.md) · [Résumé and interview guide](docs/portfolio.md)

![Canopy overview with filters, workforce totals and department rates](docs/screenshots/overview.png)

## What the data shows

Of **1,470** fictional employees, **237** were recorded as having left (16.12%). The answer to “Where were departures concentrated?” depends on the denominator.

| Department | Employees | Departures | Share who left |
| --- | ---: | ---: | ---: |
| Sales | 446 | 92 | 20.63% |
| Human Resources | 63 | 12 | 19.05% |
| Research & Development | 961 | 133 | 13.84% |

Sales had the highest rate. Research & Development accounted for the most departures because it was the largest department. The [exploratory analysis](docs/eda.md) also examines overtime, satisfaction, pay and tenure.

## Try the dashboard

- **Overview and Attrition insights** compare nine dimensions, with filters for department and overtime.
- **Employee data** validates a fictional 35-column CSV and separates rows needing review. Uploads affect the current session only.
- **Individual and Batch prediction** use the same 27 inputs. Try the [three sample profiles](examples/demo_profiles.csv) or inspect one record at a time.
- **Model performance** compares thresholds and shows validation-based feature importance. Uploaded snapshots leave the original evaluation unchanged.
- **Reports** exports PDF and CSV summaries. Use Overview for filtered results.

![Standard schedule profile showing a 4.84% score and its largest log-odds contributions](docs/screenshots/explanation.png)

The standard schedule example scores 4.84%. Changing only overtime to Yes gives 22.91%. This illustrates model sensitivity. The snapshot cannot establish why anyone left or predict departures within a defined period.

## Model results

Five-fold stratified cross-validation on 1,176 training rows compared logistic regression, gradient boosting, random forest and a decision tree against a constant baseline. Logistic regression had the highest mean average precision (0.632). Preprocessing was fitted within each fold.

On the **294-row internal holdout**, ROC-AUC was **0.796** and average precision was **0.574**. The selected cutoff maximized F1 on out-of-fold training predictions.

| Cutoff | Precision | Recall | Departures detected | False alarms |
| --- | ---: | ---: | ---: | ---: |
| 0.5000 | 68.18% | 31.91% | 15 of 47 | 7 |
| 0.4088 | 59.38% | 40.43% | 19 of 47 | 13 |

The selected rule missed 28 departures. Always predicting stay would achieve 84.01% accuracy while detecting none. The full sample was explored before splitting. These results support a classroom demonstration only. **Use fictional data and keep the app local. Do not use scores for employment decisions.**

## Run on Windows

Use Python 3.12 and PowerShell in the project root. If the environment and model already exist, start here.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [Canopy on this computer](http://127.0.0.1:8501/). Keep the terminal open and press Ctrl+C to stop the server.

### Fresh checkout

The repository includes source, tests, figures and synthetic examples. The dataset, trained models and generated exports stay local. Run these commands from a new checkout to recreate them. The [source CSV](https://github.com/IBM/employee-attrition-aif360/blob/master/data/emp_attrition.csv) is from IBM's fictional HR example.

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt -c constraints-demo.txt
if ($LASTEXITCODE) { throw "Package installation failed" }
New-Item -ItemType Directory -Force -Path data/raw | Out-Null
$csv = "data/raw/employee_attrition.csv"
if (!(Test-Path $csv)) {
    Invoke-WebRequest -Uri "https://raw.githubusercontent.com/IBM/employee-attrition-aif360/master/data/emp_attrition.csv" -OutFile $csv
}
if ((Get-FileHash $csv -Algorithm SHA256).Hash -ne "A5C31E38BD7FAFC9BC333884EB181B06B41B8E5E488E8F7CCB27199FB3BE7659") {
    throw "The CSV differs from the sample used for this project. Check the source before continuing."
}
```

Training takes several minutes. Rerunning these steps replaces derived artifacts. Only load trusted Joblib files created in a compatible environment.

```powershell
$steps = @(
    "src.data_processing.data_cleaner", "src.eda.run_eda",
    "src.data_processing.features", "src.models.train",
    "src.evaluation.evaluate", "src.evaluation.report", "src.reports"
)
foreach ($step in $steps) {
    & $python -m $step
    if ($LASTEXITCODE) { throw "Failed at $step" }
}
& $python -m pytest -q tests
if ($LASTEXITCODE) { throw "Tests failed" }
& $python -m streamlit run app.py
```

The dashboard integration test requires the generated dataset, evaluation and model. It skips when these files are absent. The version constraints record the main packages used for this demo.

## Explore the code

| Workflow | Implementation | Guide |
| --- | --- | --- |
| Validate and clean | [pandas pipeline](src/data_processing/data_cleaner.py) | [Data dictionary](docs/data_dictionary.md) |
| Encode and scale | [scikit-learn preprocessing](src/data_processing/features.py) | [Features](docs/feature_engineering.md) |
| Compare and evaluate | [Training](src/models/train.py) and [evaluation](src/evaluation/evaluate.py) | [Model selection](docs/model_training.md) |
| Score and explain | [Predictor](src/prediction/predictor.py) and [Plotly charts](dashboard/explanations.py) | [Command-line examples](docs/predictions.md) |
| Present and export | [Streamlit app](app.py) and [ReportLab PDFs](src/reports.py) | [Dashboard](docs/dashboard.md) |

For a live presentation, follow the [two-minute demo and viva questions](docs/portfolio.md).
