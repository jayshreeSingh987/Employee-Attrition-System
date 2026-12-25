"""Snapshot exploration and session-scoped dataset replacement."""
import pandas as pd
import streamlit as st

from dashboard.data import breakdown, parse_upload, subset, summary_csv
from dashboard.evidence import report_source
from src.reports import pdf_bytes
from dashboard.ui import donut, download, metrics, rates, title
from src.data_processing.data_cleaner import clean_data
from src.eda.run_eda import VIEWS

DIMENSIONS = {"Department": "Department", **{k: v[1] for k, v in VIEWS.items()}}


def filters(data):
    a, b, c = st.columns([1.5, 1, 1], vertical_alignment="bottom")
    dept = a.selectbox("Department", ["All departments", *sorted(data.Department.unique())])
    overtime = b.selectbox("Overtime", ["All schedules", "Yes", "No"])
    filtered = subset(data, dept, overtime)
    c.caption(f"Showing {len(filtered):,} of {len(data):,} records")
    if filtered.empty:
        st.info("No records match this combination. Change either filter.")
        st.stop()
    return filtered, f"{dept} / Overtime: {overtime}"


def overview(data):
    title("Workforce overview", "Explore who stayed and who left in the selected snapshot.")
    df, scope = filters(data)
    n = len(df)
    left = int(df.Attrition.eq("Yes").sum())
    metrics(("Employees", f"{n:,}"), ("Departures", f"{left:,}"),
            ("Attrition rate", f"{left/n:.2%}"), ("Retention rate", f"{1-left/n:.2%}"))
    a, b = st.columns([1, 1.55])
    with a.container(border=True):
        st.subheader("Employee outcomes")
        donut(n, left)
    with b.container(border=True):
        field = "Department" if df.Department.nunique() > 1 else "JobRole"
        st.subheader("Attrition by " + DIMENSIONS[field].lower())
        rates(breakdown(df, field))
    with st.container(border=True):
        st.subheader("Overtime comparison")
        comparison = breakdown(df, "OverTime").set_index("Group")
        if len(comparison) == 2:
            yes, no = comparison.loc["Yes"], comparison.loc["No"]
            st.write(f"**{yes.rate:.2%}** of employees recording overtime left, compared with "
                     f"**{no.rate:.2%}** without overtime. Difference: "
                     f"**{100*(yes.rate-no.rate):+.2f} percentage points**.")
        else:
            st.caption("Select all schedules to compare both overtime groups.")
        download("Export filtered summary", summary_csv(df), "filtered_summary.csv")
        download("Filtered summary · PDF", pdf_bytes(df, source=f"{report_source()} / {scope}"),
                 "filtered_summary.pdf")


def insights(data):
    title("Attrition insights", "Compare rates within groups. Smaller groups have less stable percentages.")
    df, _ = filters(data)
    with st.container(border=True):
        field = st.selectbox("Compare by", list(DIMENSIONS), format_func=DIMENSIONS.get)
        table = breakdown(df, field)
        rates(table)
        display = table.rename(columns={"employees":"Employees", "left":"Left", "rate":"Attrition"})
        display["Attrition"] = display.Attrition.map("{:.2%}".format)
        st.dataframe(display, hide_index=True, width="stretch")
        download("Export breakdown", display, "breakdown.csv")
    if field in ("Age", "Gender"):
        st.info("Use demographic patterns for aggregate fairness review only.")
    else:
        highest = table.loc[table.rate.idxmax()]
        if len(table) > 1 and table.rate.nunique() > 1:
            st.write(f"**Highest observed share** · {highest.Group} — "
                     f"{highest.left:,} departures among {highest.employees:,} records.")
        prompts = {
            "JobSatisfaction": "Review anonymous feedback and manager support across satisfaction levels.",
            "MonthlyIncome": "Compare pay bands within similar roles and experience levels.",
            "YearsAtCompany": "Review onboarding and mentoring in early tenure groups.",
            "TotalWorkingYears": "Compare early-career support across similar roles.",
        }
        st.info(prompts.get(field, "Review workload and shift coverage within comparable roles and tenure groups."))
    st.caption("These comparisons describe associations. They cannot establish why someone left.")


def activate(frame):
    st.session_state.snapshot = frame
    st.session_state.upload_version = st.session_state.get("upload_version", 0) + 1
    st.rerun()


def records(data, default):
    title("Employee data", "Use fictional CSVs only. Changes apply to this browser session.")
    with st.expander("Upload or replace dataset", expanded=default is None):
        st.caption("35 columns including Attrition and EmployeeNumber · UTF-8 · 5 MB · 10,000 rows")
        from src.data_processing.data_validator import EXPECTED
        template = default.head(0) if default is not None else pd.DataFrame(columns=sorted(EXPECTED))
        download("Download header template", template, "analytics_template.csv")
        file = st.file_uploader("Choose an analytics CSV", type=["csv"],
                                key=f"upload{st.session_state.get('upload_version', 0)}")
        if file:
            clean, review, stats = clean_data(parse_upload(file.getvalue()))
            st.write(f"Accepted **{len(clean):,}** · Duplicate copies removed "
                     f"**{stats['extra_copies_removed']}** · For review **{len(review)}**")
            if not review.empty:
                st.dataframe(review, hide_index=True)
                download("Download issues", review, "review.csv")
            if st.button("Use accepted rows", type="primary", disabled=clean.empty):
                activate(clean)
    if st.session_state.get("snapshot") is not None:
        if st.button("Clear upload and restore sample"):
            activate(None)
    if data is None:
        st.info("Load a CSV above or run the Phase 3 cleaner to create the sample.")
        return
    query = st.text_input("Search employee number or job role", placeholder="For example, Sales Executive")
    df = data
    if query.strip():
        q = query.strip()
        df = data[data.EmployeeNumber.astype(str).str.contains(q, regex=False) |
                  data.JobRole.str.contains(q, case=False, regex=False)]
    outcome = st.selectbox("Recorded outcome", ["All", "Stayed", "Left"])
    if outcome != "All":
        df = df[df.Attrition.eq("Yes" if outcome == "Left" else "No")]
    st.caption(f"{len(df):,} records · {len(data.columns)} fields")
    first = ["EmployeeNumber", "Department", "JobRole", "Attrition", "OverTime"]
    st.dataframe(df[first + [f for f in data if f not in first]], hide_index=True, width="stretch")
    download("Export visible rows", df, "employee_selection.csv")
