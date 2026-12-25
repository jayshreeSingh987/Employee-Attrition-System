"""Run with python -m streamlit run app.py from the project root."""
import csv
import streamlit as st

from dashboard import analytics, evidence, scoring
from src.data_processing.data_loader import PROJECT_ROOT, load_data

st.set_page_config(page_title="Canopy · People analytics", page_icon=":material/forest:",
                   layout="wide", initial_sidebar_state="auto")
st.html(PROJECT_ROOT / "dashboard/assets/style.css")
PAGES = [
    ("Overview", "space_dashboard"), ("Employee data", "table_view"),
    ("Attrition insights", "monitoring"), ("Individual prediction", "person_search"),
    ("Batch prediction", "group_work"), ("Model performance", "analytics"),
    ("Reports", "folder_open"),
]


def go(page):
    st.session_state.page = page


@st.cache_data(show_spinner=False)
def original(path, stamp):
    return load_data(path)


def run():
    path = PROJECT_ROOT / "data/processed/employee_attrition_clean.csv"
    default = original(path, path.stat().st_mtime_ns) if path.exists() else None
    data = st.session_state.get("snapshot")
    source = "Uploaded CSV" if data is not None else "IBM sample"
    if data is None:
        data = default
    page = st.session_state.get("page", "Overview")
    with st.sidebar:
        st.html('<div class="brand"><div>Canopy<small>People analytics</small></div></div>')
        for i, (name, icon) in enumerate(PAGES):
            if i in (0, 3, 5):
                st.html(f'<div class="eyebrow">{ {0:"Workforce",3:"Prediction lab",5:"Review"}[i] }</div>')
            st.button(name, icon=f":material/{icon}:", width="stretch",
                      type="primary" if name == page else "secondary", key=f"nav{i}",
                      on_click=go, args=(name,))
        st.divider()
        st.caption("Local portfolio demo · Fictional data only. Do not use for employment decisions.")
    if page in ("Overview", "Employee data", "Attrition insights", "Reports"):
        st.html(f'<div class="source">● &nbsp; {source} &nbsp; / &nbsp; '
                f'{len(data) if data is not None else 0:,} records</div>')
    if page == "Employee data":
        analytics.records(data, default)
    elif page == "Reports":
        evidence.reports(data)
    elif page == "Model performance":
        evidence.performance()
    elif page == "Individual prediction":
        scoring.single()
    elif page == "Batch prediction":
        scoring.batch()
    elif data is None:
        st.info("Open Employee data to load a snapshot.")
    elif page == "Overview":
        analytics.overview(data)
    else:
        analytics.insights(data)


try:
    run()
except (ValueError, KeyError, csv.Error, OSError, OverflowError) as error:
    st.error("This view could not be completed. Check the input or local project files.")
    st.text(str(error))
