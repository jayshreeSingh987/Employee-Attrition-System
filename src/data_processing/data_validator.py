"""Read-only checks for the IBM employee snapshot. Counts may overlap."""

import pandas as pd

if __package__:
    from .data_loader import load_data
else:
    from data_loader import load_data


LABELS = {
    "Attrition": {"Yes", "No"},
    "OverTime": {"Yes", "No"},
    "Over18": {"Y", "N"},
    "BusinessTravel": {"Non-Travel", "Travel_Rarely", "Travel_Frequently"},
    "Department": {"Human Resources", "Research & Development", "Sales"},
    "EducationField": {"Human Resources", "Life Sciences", "Marketing",
                       "Medical", "Other", "Technical Degree"},
    "Gender": {"Female", "Male"},
    "MaritalStatus": {"Single", "Married", "Divorced"},
    "JobRole": {"Healthcare Representative", "Human Resources",
                "Laboratory Technician", "Manager", "Manufacturing Director",
                "Research Director", "Research Scientist", "Sales Executive",
                "Sales Representative"},
}
# Check scale definitions, not the maximum salary or age in this sample.
SCALES = {
    "Education": (1, 5), "JobLevel": (1, 5), "StockOptionLevel": (0, 3),
    "EnvironmentSatisfaction": (1, 4), "JobInvolvement": (1, 4),
    "JobSatisfaction": (1, 4), "PerformanceRating": (1, 4),
    "RelationshipSatisfaction": (1, 4), "WorkLifeBalance": (1, 4),
}
COUNTS = {
    "Age", "DailyRate", "DistanceFromHome", "EmployeeCount", "EmployeeNumber",
    "HourlyRate", "MonthlyIncome", "MonthlyRate", "NumCompaniesWorked",
    "PercentSalaryHike", "StandardHours", "TotalWorkingYears",
    "TrainingTimesLastYear", "YearsAtCompany", "YearsInCurrentRole",
    "YearsSinceLastPromotion", "YearsWithCurrManager",
}
EXPECTED = COUNTS | set(SCALES) | set(LABELS)
TIME_RULES = [
    ("TotalWorkingYears", "Age"),
    ("YearsAtCompany", "TotalWorkingYears"),
    ("YearsInCurrentRole", "YearsAtCompany"),
    ("YearsSinceLastPromotion", "YearsAtCompany"),
    ("YearsWithCurrManager", "YearsAtCompany"),
]


def validate_data(data: pd.DataFrame, *, issue_masks: dict | None = None) -> dict:
    """Return counts and optionally collect row flags for the cleaner."""
    report = {
        "Rows": len(data),
        "Columns": len(data.columns),
        "Empty dataset": len(data) == 0,
        "Missing columns": sorted(EXPECTED - set(data)),
        "Unexpected columns": sorted(set(data) - EXPECTED),
        "Duplicate column names": data.columns[data.columns.duplicated()].tolist(),
        "Duplicate rows (extra copies)": int(data.duplicated().sum()),
        "Missing cells": {},
        "Type errors": {},
        "Invalid values": {},
        "Inconsistent records": {},
        "Constant columns": [],
    }
    if report["Duplicate column names"]:
        report["Checks skipped"] = "Resolve duplicate headers before field checks"
        return report

    def record(group, field, mask):
        count = int(mask.sum())
        if count:
            report[group][field] = count
            if issue_masks is not None:
                issue_masks[f"{group}: {field}"] = mask.fillna(False)

    numbers = {}
    for name, series in data.items():
        blank = series.isna() | series.astype("string").str.strip().eq("")
        record("Missing cells", name, blank)
        values = series.mask(blank)
        if values.nunique() == 1:
            report["Constant columns"].append(name)

        if name in LABELS:
            text = values.map(lambda value: isinstance(value, str))
            record("Type errors", name, values.notna() & ~text)
            record("Invalid values", name, text & ~values.isin(LABELS[name]))
        elif name in EXPECTED:
            number = pd.to_numeric(values.astype("string"), errors="coerce")
            whole = number.mod(1).eq(0).fillna(False)
            record("Type errors", name, values.notna() & ~whole)
            minimum, maximum = SCALES.get(name, (0, float("inf")))
            if name in {"Age", "EmployeeNumber", "EmployeeCount"}:
                minimum = 1
            valid = whole & number.between(minimum, maximum)
            record("Invalid values", name, whole & ~valid)
            numbers[name] = number.where(valid)

    if "EmployeeNumber" in numbers:
        ids = numbers["EmployeeNumber"].dropna()
        report["Repeated IDs (extra copies)"] = int(ids.duplicated().sum())

    for shorter, longer in TIME_RULES:
        if shorter in numbers and longer in numbers:
            record("Inconsistent records", f"{shorter} > {longer}",
                   numbers[shorter] > numbers[longer])
    return report


if __name__ == "__main__":
    try:
        summary = validate_data(load_data())
    except (OSError, ValueError) as error:
        raise SystemExit(f"Could not read dataset: {error}") from error

    print("EMPLOYEE DATA QUALITY REPORT")
    for check, result in summary.items():
        print(f"{check}: {result if result else '0'}")
