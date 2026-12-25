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
from src.reports import pdf_bytes, overtime_note
from src.eda.run_eda import compare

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


def test_pdf_scope_and_single_schedule():
    clean, _, _ = clean_data(snapshot())
    filtered = subset(clean, "Sales", "Yes")
    assert "Both schedules" in overtime_note(compare(filtered, "OverTime"))
    for detailed, pages in [(False, 1), (True, 3)]:
        content = pdf_bytes(filtered, source="Session upload", detailed=detailed)
        assert content.startswith(b"%PDF-") and content.rstrip().endswith(b"%%EOF")
        assert content.count(b"/Type /Page\n") == pages
    with pytest.raises(ValueError):
        pdf_bytes(clean.head(0), source="Empty")


@pytest.mark.parametrize("labels, expected", [
    (["Yes", "No"], "100.00 percentage points higher"),
    (["No", "Yes"], "100.00 percentage points lower"),
    (["No", "No"], "equal departure rates"),
])
def test_overtime_note(labels, expected):
    data = pd.DataFrame({"OverTime": ["Yes", "No"], "Attrition": labels})
    assert expected in overtime_note(compare(data, "OverTime"))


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
    assert "Filtered summary · PDF" in [b.label for b in app.get("download_button")]
    for i in range(1, 7):
        app.button(key=f"nav{i}").click().run()
        assert not app.exception and not app.error
        if i == 1:
            app.text_input[0].set_value("Sales Executive").run()
            assert len(app.dataframe[0].value) == 326
        if i == 3:
            app.selectbox[0].select("With overtime").run()
            assert any("Medium band" in m.value for m in app.markdown)
            assert len(app.dataframe[-1].value) == 27
            assert "Download contributions" in [b.label for b in app.get("download_button")]
        if i == 4:
            assert [m.value for m in app.metric] == ["3", "1", "1", "1"]
            app.number_input[0].set_value(2).run()
            terms = app.dataframe[-1].value
            assert terms.loc[terms.Feature == "Overtime", "Input"].item() == "Yes"
        if i == 5:
            app.radio[0].set_value("Default threshold").run()
            assert app.metric[2].value == "31.91%"
            app.radio[1].set_value("All 27").run()
            assert "Download feature importance" in [b.label for b in app.get("download_button")]
        if i == 6:
            labels = [b.label for b in app.get("download_button")]
            assert {"Executive summary · PDF", "HR analytics · PDF"} <= set(labels)
        assert not app.exception and not app.error
