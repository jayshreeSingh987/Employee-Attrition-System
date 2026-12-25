"""CSV parsing and analytics helpers. Never persist uploaded data."""
import csv
from io import StringIO

import pandas as pd

from src.data_processing.data_validator import EXPECTED
from src.data_processing.features import FEATURES
from src.eda.department_attrition import department_summary
from src.eda.run_eda import VIEWS, compare


def parse_upload(payload, prediction=False):
    if len(payload) > 5 * 1024 * 1024:
        raise ValueError("Use a CSV smaller than 5 MB.")
    reader = csv.reader(StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
    header = [name.strip() for name in next(reader, [])]
    schema = set(FEATURES) if prediction else EXPECTED
    if len(set(header)) != len(header):
        raise ValueError("Duplicate header. Use each field only once.")
    if set(header) != schema:
        missing = ", ".join(sorted(schema - set(header)))
        raise ValueError(f"Expected exactly {len(schema)} fields. "
                         f"Missing: {missing or 'none'}. Extra fields: {len(set(header)-schema)}.")
    rows = []
    for i, row in enumerate(reader, 1):
        if i > 10000:
            raise ValueError("Use at most 10,000 rows per file.")
        if len(row) != len(header):
            raise ValueError(f"Record {i} has the wrong number of fields.")
        rows.append(row)
    if not rows:
        raise ValueError("No records found. Add rows below the header.")
    return pd.DataFrame(rows, columns=header)


def subset(data, department, overtime):
    mask = pd.Series(True, index=data.index)
    if department != "All departments":
        mask &= data.Department.eq(department)
    if overtime != "All schedules":
        mask &= data.OverTime.eq(overtime)
    return data.loc[mask]


def breakdown(data, field):
    table = department_summary(data) if field == "Department" else compare(data, field)
    return table.rename_axis("Group").reset_index()


def summary_csv(data):
    frames = []
    for field in ["Department", *VIEWS]:
        table = breakdown(data, field)
        table.insert(0, "Analysis", field)
        table["percent_left"] = (100 * table.pop("rate")).round(2)
        frames.append(table)
    return pd.concat(frames, ignore_index=True).to_csv(index=False).encode("utf-8-sig")
