"""Run python -m src.eda.run_eda from the project root after data cleaning."""

import base64
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import PercentFormatter

from src.data_processing.data_loader import PROJECT_ROOT, load_data
from src.eda.department_attrition import department_summary, save_chart as plot_department
from src.eda.overall_attrition import attrition_summary, save_chart as plot_overall

# Lower endpoints are inclusive. These are descriptive groups, not model bins.
BANDS = {
    "MonthlyIncome": ([2500, 5000, 7500, 10000, 15000],
                      ["Under 2,500", "2,500–4,999", "5,000–7,499",
                       "7,500–9,999", "10,000–14,999", "15,000+"]),
    "Age": ([25, 35, 45, 55], ["Under 25", "25–34", "35–44", "45–54", "55+"]),
    "TotalWorkingYears": ([3, 6, 11, 21], ["0–2", "3–5", "6–10", "11–20", "21+"]),
    "YearsAtCompany": ([1, 3, 6, 11], ["Under 1", "1–2", "3–5", "6–10", "11+"]),
}
VIEWS = {
    "OverTime": ("overtime", "Overtime"),
    "MonthlyIncome": ("income", "Monthly income · currency unspecified"),
    "JobSatisfaction": ("satisfaction", "Job satisfaction"),
    "TotalWorkingYears": ("experience", "Total work experience · years"),
    "YearsAtCompany": ("tenure", "Years at this company"),
    "JobRole": ("role", "Job role"),
    "Age": ("age", "Age · years"),
    "Gender": ("gender", "Gender · aggregate audit"),
}
FEATURES = {
    "Attrition": "Left", "OverTime": "Overtime", "MonthlyIncome": "Income",
    "JobSatisfaction": "Satisfaction", "TotalWorkingYears": "Experience",
    "YearsAtCompany": "Tenure", "Age": "Age", "DistanceFromHome": "Distance",
    "YearsSinceLastPromotion": "Promotion gap",
}
INK, TEAL, RUST = "#102C43", "#00766D", "#BC462A"


def compare(data, field):
    """Divide leavers by the number in each group, not the whole sample."""
    attrition_summary(data)
    group = data[field]
    if field in BANDS:
        cuts, labels = BANDS[field]
        group = pd.cut(group, [0, *cuts, float("inf")], right=False, labels=labels)
    elif field == "JobSatisfaction":
        group = group.map({1: "1 · Low", 2: "2 · Medium", 3: "3 · High", 4: "4 · Very high"})
    if group.isna().any() or group.astype("string").str.strip().eq("").any():
        raise ValueError(f"Missing or invalid group in {field}")
    result = data.Attrition.eq("Yes").groupby(group, observed=True).agg(
        employees="size", left="sum"
    )
    result["rate"] = result.left / result.employees
    if field == "JobRole":
        result = result.sort_values("rate", ascending=False)
    return result


def correlations(data):
    """Pearson r. Both binary columns use 1 for Yes. Satisfaction is ordinal."""
    values = data[list(FEATURES)].copy()
    for field in ["Attrition", "OverTime"]:
        values[field] = values[field].map({"Yes": 1, "No": 0})
    if values.isna().any().any():
        raise ValueError("Incomplete correlation inputs")
    return values.rename(columns=FEATURES).corr()


def plot_rates(table, title, path):
    overall = table.left.sum() / table.employees.sum()
    height = 2.55 + .54 * len(table)
    fig, ax = plt.subplots(figsize=(11, height))
    fig.subplots_adjust(left=.285, right=.79, top=1-1.27/height, bottom=.70/height)
    fig.text(.045, 1-.49/height, title, color=INK, fontsize=20, weight="bold")
    fig.text(.045, 1-.87/height, f"Share who left within each group    /    "
             f"Dashed line = overall share ({overall:.2%})", color="#425E72", fontsize=11)
    fig.text(.85, 1-1.15/height, "LEFT / TOTAL", fontsize=9, weight="bold", color=INK)
    bars = ax.barh(table.index.astype(str), table.rate, color=TEAL, height=.58)
    ax.invert_yaxis()
    ax.set_xlim(0, max(.5, 1.25 * table.rate.max()))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DFE8EA")
    ax.axvline(overall, ls="--", color=RUST, lw=1.7)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=9, colors=INK, labelsize=10)
    for bar, row in zip(bars, table.itertuples()):
        y = bar.get_y() + bar.get_height()/2
        ax.annotate(f"{row.rate:.2%}", (row.rate, y), xytext=(6, 0),
                    textcoords="offset points", va="center", weight="bold", color=INK)
        ax.text(1.12, y, f"{row.left:,} / {row.employees:,}",
                transform=ax.get_yaxis_transform(), va="center", color=INK)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_heatmap(matrix, path):
    fig, ax = plt.subplots(figsize=(11, 8.5))
    sns.heatmap(matrix, mask=matrix.isna(), annot=True, fmt=".2f",
                cmap=sns.diverging_palette(22, 175, as_cmap=True),
                center=0, vmin=-1, vmax=1, linewidths=1, ax=ax,
                cbar_kws={"shrink": .8})
    ax.set_title("Correlation between selected variables", loc="left",
                 color=INK, weight="bold", pad=20, fontsize=18)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.text(.04, .025, "Pearson correlation   /   Left and overtime: Yes = 1, No = 0"
             "   /   Satisfaction: 1 to 4", color=INK)
    fig.tight_layout(rect=[0, .05, 1, 1])
    fig.savefig(path, dpi=140)
    plt.close(fig)

def write_report(images, tables, matrix, output):
    """Embed the charts so the HTML works offline without a server."""
    total = tables["Department"].employees.sum()
    left = tables["Department"].left.sum()
    overtime = tables["OverTime"].rate
    note = ""
    if {"Yes", "No"}.issubset(overtime.index):
        gap = (overtime["Yes"] - overtime["No"]) * 100
        note = (f"Overtime group: {overtime['Yes']:.2%} left. "
                f"No overtime: {overtime['No']:.2%}. Difference: {gap:+.2f} percentage points.")
    parts = [f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Employee attrition | Exploratory analysis</title>
<style>
body{{background:#edf3f4;color:#102c43;font:17px/1.55 system-ui;margin:0}}
main{{max-width:960px;margin:auto;padding:3vw}}
header,section{{background:white;padding:3%;margin:1.2em 0;border-radius:12px}}
header{{background:#102c43;color:white}}h1,h2{{line-height:1.2;margin:.4em 0}}
a{{color:#006961;margin-right:1em;display:inline-block;padding:.25em 0}}
img{{width:100%;display:block}}summary{{cursor:pointer;color:#006961}}
table{{border-collapse:collapse;width:100%;font-size:.88em}}
td,th{{text-align:right;padding:.4em;border-bottom:1px solid #dae6e7}}
th:first-child{{text-align:left}}details{{overflow:auto}}
@media print{{nav,details{{display:none}}section{{break-inside:avoid}}}}
</style><main><header>PEOPLE ANALYTICS &nbsp; / &nbsp; EXPLORATORY REPORT
<h1>Employee attrition</h1>
<p>{left:,} of {total:,} employees left ({left/total:.2%}). {note}</p>
<small>IBM fictional HR snapshot · No observation period specified</small></header>
<nav>"""]
    for slug, name, _ in images:
        parts.append(f'<a href="#{slug}">{name}</a>')
    parts.append("</nav>")
    for slug, name, file in images:
        image = base64.b64encode(file.read_bytes()).decode("ascii")
        parts.append(f'<section id="{slug}"><img alt="{name}" src="data:image/png;base64,{image}">')
        if name in tables:
            table = tables[name].copy()
            table["rate"] = table.rate.map("{:.2%}".format)
        else:
            table = matrix.round(3)
            parts.append("<p>Values near ±1 show stronger linear associations. "
                         "Satisfaction is an ordered score. Treat its correlation as exploratory.</p>")
        parts.append("<details><summary>View data table</summary>" + table.to_html(border=0)
                     + "</details></section>")
    parts.append("""<section><h2>How to use these findings</h2>
<p>Review workload, shift coverage and early-career support. Check whether patterns
persist within comparable roles and tenure groups before recommending changes.</p>
<p>Groups overlap across charts. Smaller groups have less stable percentages.
These comparisons cannot establish causes. Age and gender are for aggregate
auditing only. Do not use the charts to make decisions about individuals.</p>
<a href="https://github.com/IBM/employee-attrition-aif360">IBM dataset source</a>
</section></main></html>""")
    output.write_text("".join(parts), encoding="utf-8")


def main(root: Path = PROJECT_ROOT):
    data = load_data(root / "data/processed/employee_attrition_clean.csv")
    figures, exports = root / "reports/figures", root / "reports/exports"
    figures.mkdir(parents=True, exist_ok=True)
    exports.mkdir(parents=True, exist_ok=True)
    if data.EmployeeNumber.isna().any() or not data.EmployeeNumber.is_unique:
        raise ValueError("Run the cleaner before analysis: missing or duplicate employee IDs.")
    outcomes = attrition_summary(data)
    tables = {"Overall": pd.DataFrame({"employees": [len(data)],
              "left": [outcomes.at["Yes", "employees"]], "rate": [outcomes.at["Yes", "share"]]},
              index=["All employees"]), "Department": department_summary(data)}
    for field in VIEWS:
        tables[field] = compare(data, field)
    matrix = correlations(data)
    images = [("overall", "Overall", figures / "overall_attrition.png"),
              ("department", "Department", figures / "department_attrition.png")]
    plot_overall(outcomes, images[0][2])
    plot_department(tables["Department"], images[1][2])
    for field, (slug, title) in VIEWS.items():
        file = figures / f"{slug}_attrition.png"
        plot_rates(tables[field], title, file)
        images.append((slug, field, file))
    heatmap = figures / "correlation_heatmap.png"
    plot_heatmap(matrix, heatmap)
    images.append(("correlation", "Correlations", heatmap))
    summary = pd.concat(tables, names=["analysis", "group"]).reset_index()
    summary["percent_left"] = (100 * summary.pop("rate")).round(2)
    summary.to_csv(exports / "attrition_summary.csv", index=False, encoding="utf-8-sig")
    matrix.to_csv(exports / "correlations.csv", float_format="%.6f", index_label="variable")
    write_report(images, tables, matrix, exports / "attrition_report.html")
    print(f"Saved {len(images)} charts and 3 reports for {len(data)} records.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError) as error:
        raise SystemExit(f"EDA failed: {error}") from error
