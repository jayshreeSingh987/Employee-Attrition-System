"""Exercise validation with small examples, independent of the private CSV."""

import pandas as pd

from src.data_processing.data_validator import EXPECTED, validate_data


def test_schema_and_constants():
    assert len(EXPECTED) == 35
    result = validate_data(pd.DataFrame({"Age": [20, 21], "Extra": [1, 1]}))
    assert "Attrition" in result["Missing columns"]
    assert result["Unexpected columns"] == ["Extra"]
    assert result["Constant columns"] == ["Extra"]


def test_missing_invalid_types_and_ranges_are_separate():
    data = pd.DataFrame({
        "Age": [None, "unknown", -1, 20],
        "Attrition": [" ", "Yes", "Maybe", "No"],
        "JobSatisfaction": [0, 4, 2.5, 3],
    })
    original = data.copy(deep=True)
    report = validate_data(data)
    assert report["Missing cells"] == {"Age": 1, "Attrition": 1}
    assert report["Type errors"] == {"Age": 1, "JobSatisfaction": 1}
    assert report["Invalid values"] == {"Age": 1, "Attrition": 1, "JobSatisfaction": 1}
    pd.testing.assert_frame_equal(data, original)


def test_duplicate_id_can_have_different_rows():
    data = pd.DataFrame({"EmployeeNumber": [1, 1, 1], "Age": [22, 22, 23]})
    report = validate_data(data)
    assert report["Duplicate rows (extra copies)"] == 1
    assert report["Repeated IDs (extra copies)"] == 2


def test_tenure_and_missing_values():
    result = validate_data(pd.DataFrame({
        "YearsAtCompany": [4, 5, None],
        "YearsInCurrentRole": [5, 5, 2],
        "TotalWorkingYears": [6, 4, 2],
    }))
    assert result["Inconsistent records"] == {
        "YearsInCurrentRole > YearsAtCompany": 1,
        "YearsAtCompany > TotalWorkingYears": 1,
    }


def test_empty_and_duplicate_headers():
    assert validate_data(pd.DataFrame())["Empty dataset"]
    data = pd.DataFrame([[1, 2]], columns=["Age", "Age"])
    assert validate_data(data)["Duplicate column names"] == ["Age"]
