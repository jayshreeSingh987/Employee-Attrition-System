"""Single and batch fictional profile scoring via the Phase 8 API."""

import pandas as pd
import streamlit as st

from dashboard.data import parse_upload
from dashboard.explanations import label, local_view
from dashboard.ui import download, gauge, metrics, title
from src.data_processing.data_loader import PROJECT_ROOT
from src.data_processing.data_validator import LABELS, SCALES
from src.data_processing.features import FEATURES
from src.prediction.predictor import MEDIUM, load_bundle, predict_batch, predict_one

SAMPLE = PROJECT_ROOT / "examples/demo_profiles.csv"
GROUPS = {
    "Role": ["Department", "JobRole", "JobLevel", "OverTime", "BusinessTravel",
             "DistanceFromHome", "Education", "EducationField"],
    "Experience": ["TotalWorkingYears", "NumCompaniesWorked", "YearsAtCompany",
                   "YearsInCurrentRole", "YearsWithCurrManager", "YearsSinceLastPromotion",
                   "TrainingTimesLastYear"],
    "Pay": ["MonthlyIncome", "PercentSalaryHike", "StockOptionLevel", "HourlyRate",
            "DailyRate", "MonthlyRate"],
    "Ratings": ["JobSatisfaction", "EnvironmentSatisfaction", "RelationshipSatisfaction",
                "JobInvolvement", "WorkLifeBalance", "PerformanceRating"],
}


@st.cache_resource(show_spinner=False)
def model_bundle(modified):
    return load_bundle()


def get_model():
    model = PROJECT_ROOT / "saved_models/evaluated_logistic.joblib"
    if not model.is_file():
        st.warning("The local model is missing. Run Phase 7 evaluation before scoring.")
        st.stop()
    return model_bundle(model.stat().st_mtime_ns)


def boundaries(bundle):
    threshold = bundle["policy"]["threshold"]
    st.caption(f"Low below {MEDIUM:.0%} · Medium from {MEDIUM:.0%} · High from {threshold:.2%} "
               "(rounded). The lower boundary is illustrative. No forecast period is defined.")


def single():
    title("Individual prediction", "Edit a fictional profile. The score updates as you change the inputs.")
    bundle = get_model()
    demos = pd.read_csv(SAMPLE)
    left, right = st.columns([1.28, 1])
    with left.container(border=True):
        choice = st.selectbox("Starting profile", ["Standard schedule", "With overtime", "Frequent travel"])
        demo = demos.iloc[["Standard schedule", "With overtime", "Frequent travel"].index(choice)]
        if st.button("Reset profile", icon=":material/refresh:"):
            st.session_state.reset_id = st.session_state.get("reset_id", 0) + 1
        profile = {}
        for tab, (group, fields) in zip(st.tabs(list(GROUPS)), GROUPS.items()):
            cols = tab.columns(2)
            if group == "Ratings":
                tab.caption("Satisfaction & involvement: 1 low to 4 very high. Balance: 1 bad to 4 best.")
            for i, field in enumerate(fields):
                col = cols[i % 2]
                key = f"{choice}-{field}-{st.session_state.get('reset_id', 0)}"
                if field in LABELS:
                    values = sorted(LABELS[field])
                    value = col.selectbox(label(field), values, index=values.index(demo[field]), key=key)
                else:
                    low, high = SCALES.get(field, (0, None))
                    value = col.number_input(label(field), value=int(demo[field]), step=1,
                                             min_value=low, max_value=high, key=key)
                profile[field] = value
    with right.container(border=True):
        st.subheader("Model estimate")
        result = predict_one(profile, bundle)
        gauge(result["probability"], result["threshold"])
        st.write(f"**{result['risk_band']} band**  ·  Predicted attrition: {result['predicted_attrition']}")
        boundaries(bundle)
        st.divider()
        st.subheader("Largest score contributions")
        for n in range(1, 4):
            change = result[f"log_odds_change_{n}"]
            st.write(f"{label(result[f'factor_{n}'])}  **{change:+.3f}**")
        st.caption("Positive values raise model log-odds relative to a synthetic reference. "
                   "These are not percentages or causes.")
        download("Download result", pd.DataFrame([result]), "profile_result.csv")
    local_view(profile, bundle, result)


def batch():
    title("Batch prediction", "Score up to 10,000 fictional profiles. Keep the input order for matching results.")
    bundle = get_model()
    with st.container(border=True):
        download("Example CSV · 27 fields", SAMPLE.read_bytes(), "demo_profiles.csv")
        file = st.file_uploader("Upload profiles without IDs, names or Attrition", type=["csv"])
        if file is None:
            st.caption("Showing the three built-in examples. Upload a CSV to replace them.")
        data = parse_upload(file.getvalue() if file else SAMPLE.read_bytes(), prediction=True)
        with st.expander("Preview inputs"):
            st.dataframe(data[FEATURES].head(20), hide_index=True)
        with st.spinner("Checking and scoring profiles…"):
            results = predict_batch(data, bundle)
    counts = results.risk_band.value_counts()
    metrics(("Profiles", len(results)), *[(band, counts.get(band, 0)) for band in ["Low", "Medium", "High"]])
    boundaries(bundle)
    display = results.copy()
    display["probability"] = display.probability.map("{:.2%}".format)
    st.dataframe(display, hide_index=True, width="stretch")
    download("Download all predictions", results, "predictions.csv")
    record = st.number_input("Explain record number", min_value=1, max_value=len(results), step=1)
    local_view(data.iloc[record-1].to_dict(), bundle, results.iloc[record-1])
