"""Synthetic records let us test the cleaner without sharing the IBM file."""

import pandas as pd
import pytest

from src.data_processing.data_cleaner import clean_data
from src.data_processing.data_validator import EXPECTED, LABELS


def employee(number=1, **changes):
    record = dict.fromkeys(EXPECTED, 1)
    record.update({field: sorted(labels)[0] for field, labels in LABELS.items()})
    record.update(EmployeeNumber=number, Age=35, Attrition="Yes", Department="Sales")
    record.update(changes)
    return record


def test_normalization_duplicates_and_repeatability():
    raw = pd.DataFrame([employee(), employee(Attrition=" yes ", Age="35.0")])
    before = raw.copy()
    clean, review, report = clean_data(raw)
    assert review.empty and report["extra_copies_removed"] == 1
    assert len(clean) == 1 and clean.at[0, "Age"] == 35
    pd.testing.assert_frame_equal(raw, before)
    pd.testing.assert_frame_equal(clean_data(clean)[0], clean)


def test_conflicting_ids_are_not_chosen_arbitrarily():
    raw = pd.DataFrame([employee(), employee("01", Age=41), employee(2)])
    clean, review, _ = clean_data(raw)
    assert clean.EmployeeNumber.tolist() == [2]
    assert review.record_number.tolist() == [1, 2]
    assert review.reason.str.contains("Conflicting").all()


@pytest.mark.parametrize("changes,reason", [
    ({"Attrition": " "}, "Missing cells"),
    ({"Age": "abc"}, "Type errors"),
    ({"Age": 22.5}, "Type errors"),
    ({"Department": "Unknown"}, "Invalid values"),
    ({"JobSatisfaction": 6}, "Invalid values"),
    ({"YearsInCurrentRole": 5}, "Inconsistent records"),
])
def test_bad_record_goes_to_review(changes, reason):
    clean, review, report = clean_data(pd.DataFrame([employee(**changes)]))
    assert clean.empty and report["rows_for_review"] == 1
    assert reason in review.at[0, "reason"]


def test_wrong_schema():
    with pytest.raises(ValueError):
        clean_data(pd.DataFrame({"Age": [25]}))
