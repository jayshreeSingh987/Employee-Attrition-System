"""Local score breakdowns and global validation evidence."""
import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.ui import INK, TEAL, ORANGE, download, show
from src.prediction.predictor import contributions, validate_profiles


def label(field):
    return re.sub(r"(?<!^)(?=[A-Z])", " ", field).replace("Over Time", "Overtime")


def profile_table(profile, bundle):
    model = bundle["model"]
    row = validate_profiles(pd.DataFrame([profile]), model)
    reference, effects = contributions(model, row)
    changes = effects.iloc[0].sort_values(key=abs, ascending=False, kind="stable")
    return reference, pd.DataFrame({
        "Feature": changes.index.map(label),
        "Input": row.iloc[0].reindex(changes.index).astype(str).to_numpy(),
        "Log-odds change": changes.to_numpy(),
    })


def local_view(profile, bundle, result):
    baseline, table = profile_table(profile, bundle)
    with st.container(border=True):
        st.subheader("What shaped this score?")
        st.caption("Orange bars raise the score relative to the reference. Teal bars lower it. "
                   "The values are changes in log-odds, not percentage points.")
        top = table.head(8).iloc[::-1]
        changes = top["Log-odds change"]
        fig = go.Figure(go.Bar(
            y=top.Feature, x=changes, orientation="h", customdata=top.Input,
            marker_color=[ORANGE if x > 0 else TEAL for x in changes],
            texttemplate="%{x:+.3f}", textposition="outside", cliponaxis=False,
            hovertemplate="%{y} · %{customdata}<br>Change %{x:+.4f}<extra></extra>",
        ))
        bound = max(.001, changes.abs().max()) * 1.45
        fig.update_xaxes(range=[-bound, bound], zerolinecolor=INK, showticklabels=False,
                         showgrid=False, fixedrange=True)
        fig.update_yaxes(automargin=True, fixedrange=True)
        show(fig, 310, dict(l=8, r=42, t=8, b=8))
        net = table["Log-odds change"].sum()
        st.write(f"Reference **{baseline:+.3f}** plus all 27 contributions **{net:+.3f}** "
                 f"gives **{baseline+net:+.3f}** in log-odds, or **{result['probability']:.2%}** "
                 "after the logistic conversion.")
        st.caption("The reference uses training averages for numeric and rating fields and gives "
                   "each known category equal weight. The chart shows the eight largest changes "
                   "by magnitude. These describe model behavior and cannot establish causes.")
        with st.expander("Inspect all 27 contributions"):
            st.dataframe(table, hide_index=True, width="stretch")
            download("Download contributions", table.assign(reference_log_odds=baseline),
                     "contributions.csv")


def global_view(path):
    if not path.is_file():
        st.info("Run the Phase 7 evaluation to generate feature importance.")
        return
    data = pd.read_csv(path).sort_values("mean_ap_drop", ascending=False)
    with st.container(border=True):
        st.subheader("Feature importance")
        st.caption("How much average precision did the model lose when one field was shuffled "
                   "in validation data? Larger drops indicate greater reliance on that field.")
        count = st.radio("Features shown", ["Top 10", "All 27"], horizontal=True)
        rows = data.head(10) if count == "Top 10" else data
        rows = rows.iloc[::-1]
        fig = go.Figure(go.Bar(
            x=rows.mean_ap_drop, y=rows.feature.map(label), orientation="h",
            marker_color=TEAL, customdata=rows.fold_sd,
            error_x=dict(type="data", array=rows.fold_sd, color=INK, thickness=1.3, width=4),
            hovertemplate="%{y}<br>Mean drop %{x:.4f}<br>Fold SD %{customdata:.4f}<extra></extra>",
        ))
        fig.update_xaxes(title="Mean drop in average precision", zerolinecolor=INK)
        fig.update_yaxes(automargin=True)
        show(fig, 55 + len(rows)*30, dict(l=10, r=22, t=6, b=45))
        st.caption("Lines show one standard deviation across training folds. A negative drop means "
                   "shuffling improved the metric. Related features can share importance. "
                   "This ranking cannot tell you which way a field moves one profile's score.")
        download("Download feature importance", data, "feature_importance.csv")
