"""Small synthetic samples for the EDA calculations."""
import pandas as pd
import pytest

from src.eda.run_eda import FEATURES, attrition_summary, compare, correlations, department_summary


def test_rates_are_within_group_and_use_weighted_total():
    data = pd.DataFrame({"Department": ["A", "B", "B", "B"],
                         "Attrition": ["Yes", "Yes", "No", "No"]})
    result = department_summary(data)
    assert result.loc["A", "rate"] == 1
    assert result.loc["B", "rate"] == pytest.approx(1 / 3)
    assert attrition_summary(data).at["Yes", "share"] == .5


@pytest.mark.parametrize("field,edge", [
    ("Age", 25), ("TotalWorkingYears", 3), ("MonthlyIncome", 2500),
    ("YearsAtCompany", 1),
])
def test_cutoff_starts_next_group(field, edge):
    frame = pd.DataFrame({field: [edge-1, edge, edge], "Attrition": ["No", "Yes", "No"]})
    table = compare(frame, field)
    assert table.employees.tolist() == [1, 2]
    assert table.rate.tolist() == [0, .5]


def test_absent_class_and_missing_label():
    frame = pd.DataFrame({"Attrition": ["No"]})
    assert attrition_summary(frame).at["Yes", "employees"] == 0
    with pytest.raises(ValueError):
        attrition_summary(pd.DataFrame({"Attrition": [None]}))


def test_unknown_satisfaction_not_silently_dropped():
    with pytest.raises(ValueError):
        compare(pd.DataFrame({"JobSatisfaction": [9], "Attrition": ["Yes"]}),
                "JobSatisfaction")


def test_binary_direction_and_no_identifiers():
    data = pd.DataFrame({key: [1, 2, 3] for key in FEATURES})
    data["Attrition"] = data["OverTime"] = ["No", "Yes", "Yes"]
    data["EmployeeNumber"] = [30, 10, 20]
    matrix = correlations(data)
    assert matrix.loc["Overtime", "Left"] == pytest.approx(1)
    assert "EmployeeNumber" not in matrix
