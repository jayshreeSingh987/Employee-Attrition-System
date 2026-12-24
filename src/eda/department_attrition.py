"""Run from the project root with python -m src.eda.department_attrition."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from src.data_processing.data_loader import PROJECT_ROOT, load_data


def department_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate each department's share of records labelled Yes."""
    required = {"Department", "Attrition"}
    if data.empty or not required.issubset(data):
        raise ValueError("Expected department and attrition records.")
    if not data["Attrition"].isin(["Yes", "No"]).all():
        raise ValueError("Expected Yes or No for every Attrition value.")
    if data["Department"].fillna("").str.strip().eq("").any():
        raise ValueError("Missing department.")

    # True counts as 1 and False as 0 when summed.
    groups = data["Attrition"].eq("Yes").groupby(data["Department"], observed=True)
    summary = groups.agg(employees="size", left="sum")
    summary["rate"] = summary["left"] / summary["employees"]
    return summary.sort_values("rate", ascending=False)


def save_chart(summary: pd.DataFrame, path: Path) -> None:
    """Show rates on a common scale with the underlying counts alongside."""
    overall = summary["left"].sum() / summary["employees"].sum()
    ink, muted, teal = "#102C43", "#425E72", "#00766D"
    fig, ax = plt.subplots(figsize=(11, 4.8))
    fig.subplots_adjust(left=.29, right=.80, top=.70, bottom=.24)
    fig.text(.055, .88, "Attrition by department", fontsize=22, weight="bold", color=ink)
    fig.text(.055, .79, f"Overall share who left: {overall:.2%}   |   "
             f"{summary['left'].sum():,} of {summary['employees'].sum():,} employees",
             fontsize=12, color=muted)
    fig.text(.86, .72, "LEFT / TOTAL", color=muted, fontsize=9, weight="bold")
    bars = ax.barh(summary.index, summary["rate"], color=teal, height=.50)
    ax.invert_yaxis()
    ax.set_xlim(0, max(.05, summary["rate"].max() * 1.28))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DFE8EA")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=10, colors=ink, labelsize=11)
    for bar, row in zip(bars, summary.itertuples()):
        y = bar.get_y() + bar.get_height() / 2
        ax.annotate(f"{row.rate:.2%}", (row.rate, y), xytext=(7, 0),
                    textcoords="offset points", va="center", color=ink, weight="bold")
        ax.text(1.12, y, f"{row.left:,} / {row.employees:,}",
                transform=ax.get_yaxis_transform(), va="center", color=ink, fontsize=11)
    fig.text(.055, .055, "IBM fictional HR dataset  /  Each percentage uses that department's "
             "headcount. No time period is specified.", color=muted, fontsize=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=.28)
    plt.close(fig)


def main() -> None:
    data = load_data(PROJECT_ROOT / "data/processed/employee_attrition_clean.csv")
    summary = department_summary(data)
    print(summary.to_string(formatters={"rate": "{:.2%}".format}))
    save_chart(summary, PROJECT_ROOT / "reports/figures/department_attrition.png")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        raise SystemExit(f"Analysis failed: {error}") from error
