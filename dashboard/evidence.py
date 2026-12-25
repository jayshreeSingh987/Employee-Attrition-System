"""Original evaluation artifacts stay independent of session uploads."""
import json
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.data import summary_csv
from dashboard.ui import TEAL, ORANGE, show, title, metrics, download
from src.data_processing.data_loader import PROJECT_ROOT
from src.reports import SAMPLE, pdf_bytes

EXPORTS = PROJECT_ROOT / "reports/exports"


def performance():
    title("Model performance", "Logistic regression · IBM fictional sample · Independent of session uploads")
    info = json.loads((EXPORTS / "evaluation.json").read_text(encoding="utf-8"))
    option = st.radio("Decision rule", ["Selected threshold", "Default threshold"], horizontal=True)
    result = info["selected" if option.startswith("Selected") else "default"]
    stats = result["classification"]["Left"]
    metrics(("Accuracy", f"{result['accuracy']:.2%}"), ("Precision", f"{stats['precision']:.2%}"),
            ("Recall", f"{stats['recall']:.2%}"), ("F1 score", f"{stats['f1-score']:.3f}"))
    a, b = st.columns(2)
    with a.container(border=True):
        st.subheader("Confusion matrix")
        st.caption(f"{info['records']} test records · cutoff {result['threshold']:.4f}")
        matrix = result["confusion_matrix"]
        labels = ["Stayed", "Left"]
        fig = go.Figure(go.Heatmap(z=[[1,0],[0,1]], text=matrix, texttemplate="%{text}",
                        textfont_size=24, x=labels, y=labels, xgap=5, ygap=5,
                        colorscale=["#FBE8DF", "#D6F2E8"], showscale=False,
                        hovertemplate="Actual %{y} · Predicted %{x} · %{text}<extra></extra>"))
        fig.update_yaxes(autorange="reversed", title="Actual")
        fig.update_xaxes(title="Predicted")
        show(fig, 266, dict(l=70,r=10,t=12,b=54))
        st.caption(f"Detected {matrix[1][1]} of {info['positives']} leavers. "
                   f"Missed {matrix[1][0]}. False alarms: {matrix[0][1]}.")
    with b.container(border=True):
        st.subheader("Ranking quality")
        curve = st.selectbox("Curve", ["ROC", "Precision vs recall", "Calibration"])
        name, x, y = {"ROC": ("roc_curve", "fpr", "tpr"),
                      "Precision vs recall": ("precision_recall_curve", "recall", "precision"),
                      "Calibration": ("reliability", "predicted", "observed")}[curve]
        df = pd.read_csv(EXPORTS / f"{name}.csv")
        fig = go.Figure(go.Scatter(x=df[x], y=df[y], mode="lines", line_color=TEAL))
        reference = [info["positives"]/info["records"]]*2 if x == "recall" else [0,1]
        fig.add_scatter(x=[0,1], y=reference, mode="lines", line=dict(color=ORANGE,dash="dot"))
        fig.update_layout(showlegend=False)
        fig.update_xaxes(title=x.upper(), range=[0,1])
        fig.update_yaxes(title=y.upper(), range=[0,1.02])
        show(fig, 216, dict(l=56,r=15,b=50,t=8))
        st.caption(f"ROC-AUC {info['roc_auc']:.3f} · Average precision {info['average_precision']:.3f}"
                   f" · Brier error {info['brier']:.3f}")
    with st.expander("Explore feature importance and model comparison"):
        imp = pd.read_csv(EXPORTS / "feature_importance.csv")
        st.write("**Training folds** · Average precision lost when each feature was shuffled")
        st.dataframe(imp, hide_index=True)
        scores = pd.read_csv(EXPORTS / "model_comparison.csv")
        st.write("**Cross-validation** · Mean training-fold results")
        st.dataframe(scores[["model","average_precision","roc_auc","accuracy","precision","recall","f1"]],
                     hide_index=True)
    st.caption("Internal validation only. The full sample was explored before splitting.")


def report_source():
    return SAMPLE if st.session_state.get("snapshot") is None else "Session upload"


def reports(data):
    title("Reports", "Download snapshot summaries and original model evidence.")
    if data is not None:
        with st.container(border=True):
            st.subheader("Active snapshot")
            st.caption(f"All {len(data):,} records, without view filters.")
            source = report_source()
            download("Executive summary · PDF", pdf_bytes(data, source=source), "executive_summary.pdf")
            download("HR analytics · PDF", pdf_bytes(data, source=source, detailed=True), "hr_analytics.pdf")
            download("Group summaries · CSV", summary_csv(data), "snapshot_summary.csv")
    st.subheader("Original IBM sample")
    st.caption("These files were generated in earlier phases and never change with an upload.")
    for text, name in [
        ("Workforce analysis · HTML","attrition_report.html"),
        ("Model evaluation · HTML","evaluation_report.html"),
        ("Model comparison · CSV","model_comparison.csv"),
        ("Classification report · CSV","classification_report.csv"),
        ("Feature importance · CSV","feature_importance.csv"),
        ("Correlation matrix · CSV","correlations.csv"),
    ]:
        path = EXPORTS / name
        if path.is_file():
            download(text, path.read_bytes(), name)
        else:
            st.caption(f"{name} is unavailable. Regenerate the original reports.")
