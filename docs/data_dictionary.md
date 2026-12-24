# Employee attrition data dictionary

One row represents one fictional employee. The [IBM CSV](https://raw.githubusercontent.com/IBM/employee-attrition-aif360/master/data/emp_attrition.csv) is stored locally as `data/raw/employee_attrition.csv`. See the [dataset description and rating codes](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset).

**Snapshot** — 1,470 unique employee IDs, 35 columns and zero missing cells detected by the project loader. Of these employees, 237 left (16.12%) and 1,233 stayed (83.88%). The file gives no prediction horizon or departure dates. Use it for classification practice. It cannot establish why someone left or predict a departure within a specific number of months.

## Reading the table

The columns follow CSV order. Pandas reads whole numbers as `int64` and text as `str` in this environment. Ranges show observed minimum and maximum values. They may contain gaps and should not become automatic input limits.

- **Numeric**, **Category** and **Ordered** mark candidate model inputs. Categories have distinct labels. Ordered codes have a ranking, but a one-step difference may have a different meaning at different points on the scale.
- **Target** is the outcome. Keep it out of the inputs. Treat Yes as the positive class.
- **Audit** fields are reserved for aggregate analysis and fairness checks, outside the initial model.
- **Exclude** covers the unique identifier and three constant fields. Preserve them in the original CSV.

## Column reference

| # | Column | Pandas type | Observed values | Meaning | Initial use |
|---:|---|---|---|---|---|
| 1 | `Age` | int64 | 18–60 | Age in years | Audit |
| 2 | `Attrition` | str | No, Yes | Recorded departure. Yes means the employee left. | Target |
| 3 | `BusinessTravel` | str | Non-Travel, Travel_Frequently, Travel_Rarely | Business travel frequency | Category |
| 4 | `DailyRate` | int64 | 102–1499 | Recorded daily rate | Numeric |
| 5 | `Department` | str | Human Resources, Research & Development, Sales | Organizational unit | Category |
| 6 | `DistanceFromHome` | int64 | 1–29 | Home-to-work distance. Unit unspecified. | Numeric |
| 7 | `Education` | int64 | 1–5 | Highest education level. See scale below. | Ordered |
| 8 | `EducationField` | str | Human Resources, Life Sciences, Marketing, Medical, Other, Technical Degree | Field of study | Category |
| 9 | `EmployeeCount` | int64 | 1 | Constant row count indicator | Exclude |
| 10 | `EmployeeNumber` | int64 | 1–2068 | Unique employee ID. Use for record checks only. | Exclude |
| 11 | `EnvironmentSatisfaction` | int64 | 1–4 | Satisfaction with working environment | Ordered |
| 12 | `Gender` | str | Female, Male | Gender categories recorded in this sample | Audit |
| 13 | `HourlyRate` | int64 | 30–100 | Recorded hourly rate | Numeric |
| 14 | `JobInvolvement` | int64 | 1–4 | Degree of involvement in work | Ordered |
| 15 | `JobLevel` | int64 | 1–5 | Job seniority level | Ordered |
| 16 | `JobRole` | str | 9 roles listed below | Job title or function | Category |
| 17 | `JobSatisfaction` | int64 | 1–4 | Satisfaction with the job | Ordered |
| 18 | `MaritalStatus` | str | Divorced, Married, Single | Recorded marital status | Audit |
| 19 | `MonthlyIncome` | int64 | 1009–19999 | Monthly income | Numeric |
| 20 | `MonthlyRate` | int64 | 2094–26999 | Monthly rate, a separate field from MonthlyIncome | Numeric |
| 21 | `NumCompaniesWorked` | int64 | 0–9 | Recorded number of companies worked for | Numeric |
| 22 | `Over18` | str | Y | Constant age flag. Age includes 18. | Exclude |
| 23 | `OverTime` | str | No, Yes | Whether the employee worked overtime | Category |
| 24 | `PercentSalaryHike` | int64 | 11–25 | Salary increase in percent | Numeric |
| 25 | `PerformanceRating` | int64 | 3, 4 | Performance grade. Only two levels observed. | Ordered |
| 26 | `RelationshipSatisfaction` | int64 | 1–4 | Satisfaction with workplace relationships | Ordered |
| 27 | `StandardHours` | int64 | 80 | Constant hours value. Period unspecified. | Exclude |
| 28 | `StockOptionLevel` | int64 | 0–3 | Stock option level | Ordered |
| 29 | `TotalWorkingYears` | int64 | 0–40 | Total years of work experience | Numeric |
| 30 | `TrainingTimesLastYear` | int64 | 0–6 | Number of training sessions last year | Numeric |
| 31 | `WorkLifeBalance` | int64 | 1–4 | Work-life balance rating | Ordered |
| 32 | `YearsAtCompany` | int64 | 0–40 | Years with the current employer | Numeric |
| 33 | `YearsInCurrentRole` | int64 | 0–18 | Years in the current role | Numeric |
| 34 | `YearsSinceLastPromotion` | int64 | 0–15 | Years since the most recent promotion | Numeric |
| 35 | `YearsWithCurrManager` | int64 | 0–17 | Years reporting to the current manager | Numeric |

## How to read the codes

| Field | Code meanings |
|---|---|
| Education | 1 Below college · 2 College · 3 Bachelor · 4 Master · 5 Doctor |
| EnvironmentSatisfaction, JobSatisfaction, RelationshipSatisfaction, JobInvolvement | 1 Low · 2 Medium · 3 High · 4 Very high |
| WorkLifeBalance | 1 Bad · 2 Good · 3 Better · 4 Best |
| PerformanceRating | 3 Excellent · 4 Outstanding (observed codes only) |

**JobRole** includes Healthcare Representative, Human Resources, Laboratory Technician, Manager, Manufacturing Director, Research Director, Research Scientist, Sales Executive and Sales Representative.

## Modelling checks

Keep income and rate fields separate. The CSV gives no currency or conversion formula. Before training, verify which inputs would be available at prediction time, especially salary changes and performance ratings. Fit preprocessing on training data only. Compare recall for departures against the baseline that always predicts No, which achieves 83.88% accuracy but misses every departure.
