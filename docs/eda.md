# Phase 4 | Employee attrition

[IBM fictional HR data](https://github.com/IBM/employee-attrition-aif360) · 1,470 records · 237 recorded departures (16.12%). No observation window is specified. Percentages describe this snapshot and are not annual rates or individual forecasts.

![Overtime comparison](../reports/figures/overtime_attrition.png)

## Where to investigate

- Overtime: 127 of 416 left (30.53%) compared with 110 of 1,054 (10.44%). The 20.09 percentage point difference warrants comparing shift coverage within similar roles and experience levels.
- Experience: 54 of 123 with 0–2 working years left (43.90%). Separately, 16 of 44 in their first year at this employer left (36.36%). Review onboarding and mentorship. These groups overlap.
- Job satisfaction: 22.84% of the lowest group left versus 11.33% of the highest. Middle groups were similar.
- Monthly income: the lowest band recorded 34.38% departures. The pattern was not monotonic. Compare pay within job levels before drawing conclusions. Currency is unspecified.
- Sales representatives had the highest role percentage (33 of 83). R&D had the most departures by department (133 of 961). Rates and counts answer different questions.

## Interpretation

Each rate is the number labelled Yes divided by all records in that group. Groups from different breakdowns must not be added. Small samples can yield unstable rates. Use age and gender only for aggregate audits. The heatmap uses Pearson correlations with Yes coded as 1. Among the displayed fields, overtime had the strongest absolute correlation with departure (r = 0.246), a modest association. The satisfaction scale is ordinal. These unadjusted patterns do not establish causation.

## Reproduce from the project root

Use the project environment and the cleaned CSV described in [the data dictionary](data_dictionary.md). The source CSV stays local. Run these commands in PowerShell after installing requirements and placing the IBM CSV at `data/raw/employee_attrition.csv`.

```powershell
.\.venv\Scripts\python.exe -m src.data_processing.data_cleaner
.\.venv\Scripts\python.exe -m src.eda.run_eda
.\.venv\Scripts\python.exe -m pytest -q tests
```

Open `reports/exports/attrition_report.html` locally. Expand View data table to inspect counts. The same folder contains attrition_summary.csv and correlations.csv. The eleven PNG charts are under reports/figures. Only publish plots of the fictional sample. Review and suppress small groups before sharing any future real data.
