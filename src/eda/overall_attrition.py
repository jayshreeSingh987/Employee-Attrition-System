"""Run with python -m src.eda.overall_attrition from the project root."""

import matplotlib.pyplot as plt
import pandas as pd

from src.data_processing.data_loader import PROJECT_ROOT, load_data


def attrition_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Count each outcome, retaining zero counts for a one-class sample."""
    if data.empty or "Attrition" not in data:
        raise ValueError("Expected a non-empty dataset with an Attrition column.")
    labels = data["Attrition"]
    if not labels.isin(["Yes", "No"]).all():
        raise ValueError("Every Attrition label must be Yes or No.")
    counts = labels.value_counts().reindex(["Yes", "No"], fill_value=0)
    return pd.DataFrame({"employees": counts, "share": counts / len(data)})


def save_chart(summary, path):
    """Display the count and share of each outcome on a common denominator."""
    ink, muted = "#102C43", "#425E72"
    colors = ["#BC462A", "#00766D"]
    fig = plt.figure(figsize=(10, 5.4), facecolor="white")
    fig.text(.055, .865, "Employee attrition", fontsize=24, color=ink, weight="bold")
    fig.text(.055, .793, "Share of employees by recorded outcome", fontsize=12, color=muted)
    ax = fig.add_axes([.035, .135, .43, .625])
    ax.pie(summary.employees, colors=colors, startangle=90, counterclock=False,
           radius=1.2, wedgeprops=dict(width=.34, edgecolor="white", linewidth=2))
    ax.text(0, .07, f"{summary.employees.sum():,}", ha="center", fontsize=25,
            color=ink, weight="bold")
    ax.text(0, -.19, "employees", ha="center", fontsize=12, color=muted)
    for row, name, color, y in zip(summary.itertuples(), ["Left", "Stayed"],
                                   colors, [.59, .33]):
        fig.text(.53, y, name, fontsize=16, weight="bold", color=color)
        fig.text(.94, y, f"{row.share:.2%}", ha="right", fontsize=21,
                 weight="bold", color=color)
        fig.text(.53, y-.07, f"{row.employees:,} employees", fontsize=12, color=muted)
    fig.text(.055, .05, "Source: IBM fictional HR dataset   /   No time period specified",
             fontsize=10, color=muted)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    data = load_data(PROJECT_ROOT / "data/processed/employee_attrition_clean.csv")
    summary = attrition_summary(data)
    print(summary.to_string(formatters={"share": "{:.2%}".format}))
    save_chart(summary, PROJECT_ROOT / "reports/figures/overall_attrition.png")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Analysis failed: {error}") from error
