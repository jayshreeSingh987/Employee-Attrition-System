"""Dashboard checks using fictional data and Streamlit's in-process browser."""
from io import BytesIO

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.data import parse_upload, subset, summary_csv
from dashboard.scoring import GROUPS
from src.data_processing.data_cleaner import clean_data
from src.data_processing.data_loader import PROJECT_ROOT
from src.data_processing.data_validator import EXPECTED
from src.data_processing.features import FEATURES

DEMO = (PROJECT_ROOT / "examples/demo_profiles.csv").read_bytes()
SAMPLE = PROJECT_ROOT / "data/processed/employee_attrition_clean.csv"


def snapshot():
    rows = parse_upload(DEMO, prediction=True)
    return rows.assign(Age=35, EmployeeNumber=[10, 11, 12], EmployeeCount=1, Gender="Male",
                       Over18="Y", MaritalStatus="Single", StandardHours=80,
                       Attrition=["No", "No", "Yes"])


def test_both_schemas():
    assert sorted(k for group in GROUPS.values() for k in group) == sorted(FEATURES)
    with pytest.raises(ValueError, match="35 fields"):
        parse_upload(DEMO)
    frame = parse_upload(snapshot().to_csv(index=False).encode())
    clean, issues, _ = clean_data(frame)
    assert len(clean) == 3 and issues.empty and set(clean) == EXPECTED
    with pytest.raises(ValueError, match="27 fields"):
        parse_upload(snapshot().to_csv(index=False).encode(), prediction=True)


def test_filtered_csv():
    clean, _, _ = clean_data(snapshot())
    filtered = subset(clean, "Sales", "Yes")
    report = pd.read_csv(BytesIO(summary_csv(filtered)))
    assert len(filtered) == 2
    assert report.groupby("Analysis").employees.sum().eq(2).all()
    assert report.groupby("Analysis").left.sum().eq(1).all()
    assert subset(clean, "Human Resources", "Yes").empty


@pytest.mark.parametrize("payload", [b"x,x\n1,2", DEMO.splitlines()[0],
                                     DEMO + b"\n1,2", b"x" * (5*1024*1024+1)])
def test_invalid_upload(payload):
    with pytest.raises(ValueError):
        parse_upload(payload, prediction=True)


@pytest.mark.skipif(not SAMPLE.exists() or not (PROJECT_ROOT / "saved_models/evaluated_logistic.joblib").exists()
                    or not (PROJECT_ROOT / "reports/exports/evaluation.json").exists(),
                    reason="Needs local Phase 3 and 7 outputs")
def test_local_app_pages():
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=180).run()
    assert app.metric[0].value == "1,470"
    app.selectbox[0].select("Sales").run()
    assert app.metric[0].value == "446"
    for i in range(1, 7):
        app.button(key=f"nav{i}").click().run()
        assert not app.exception and not app.error
        if i == 1:
            app.text_input[0].set_value("Sales Executive").run()
            assert len(app.dataframe[0].value) == 326
        if i == 3:
            app.selectbox[0].select("With overtime").run()
            assert any("Medium band" in m.value for m in app.markdown)
        if i == 4:
            assert [m.value for m in app.metric] == ["3", "1", "1", "1"]
        if i == 5:
            app.radio[0].set_value("Default threshold").run()
            assert app.metric[2].value == "31.91%"
        assert not app.exception and not app.error
