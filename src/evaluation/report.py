"""Render aggregate Phase 7 outputs without re-scoring employee records."""

import base64
import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_processing.data_loader import PROJECT_ROOT

INK, TEAL, RED = "#112F45", "#00766D", "#B6442C"


def render(root=PROJECT_ROOT):
    source = root / "reports/exports"
    dest = root / "reports/figures"
    dest.mkdir(parents=True, exist_ok=True)
    info = json.loads((source / "evaluation.json").read_text(encoding="utf-8"))
    policy = info["policy"]
    selected = info["selected"]
    cutoff = selected["threshold"]
    left = selected["classification"]["Left"]
    rate = info["positives"] / info["records"]
    pictures = []

    def save(fig, slug, title):
        path = dest / f"{slug}.png"
        fig.tight_layout(pad=1.6)
        fig.savefig(path, dpi=145, facecolor="white")
        plt.close(fig)
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        pictures.append(f'<img src="data:image/png;base64,{encoded}" alt="{title}">')

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for key, ax in zip(["default", "selected"], axes):
        cells = np.asarray(info[key]["confusion_matrix"])
        ax.set_title(f"{key.title()} cutoff  ·  {info[key]['threshold']:.4f}",
                     color=INK, weight="bold", pad=12)
        for i, j in np.ndindex(2, 2):
            color = TEAL if i == j else RED
            ax.add_patch(plt.Rectangle((j, i), 1, 1, color=color, alpha=.11))
            ax.text(j+.5, i+.43, str(cells[i, j]), ha="center", va="center",
                    color=color, weight="bold", fontsize=24)
            ax.text(j+.5, i+.69, [["Correct stay", "False alarm"], ["Missed", "Detected"]][i][j],
                    color=INK, ha="center", va="center", fontsize=10)
        ax.set(xlim=(0, 2), ylim=(2, 0), xlabel="Predicted", ylabel="Actual")
        ax.set_xticks([.5, 1.5], ["Stayed", "Left"])
        ax.set_yticks([.5, 1.5], ["Stayed", "Left"])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
    save(fig, "confusion_matrix", "Holdout confusion matrices")

    for name, x, y, xlabel, ylabel, title in [
        ("roc_curve", "fpr", "tpr", "False positive rate", "True positive rate",
         f"ROC curve   /   AUC {info['roc_auc']:.3f}"),
        ("precision_recall_curve", "recall", "precision", "Recall", "Precision",
         f"Precision vs recall   /   AP {info['average_precision']:.3f}"),
        ("reliability", "predicted", "observed", "Mean predicted probability",
         "Observed share who left", f"Reliability   /   Brier score {info['brier']:.4f}"),
    ]:
        frame = pd.read_csv(source / f"{name}.csv")
        fig, ax = plt.subplots(figsize=(7, 4.8))
        ax.set(xlim=(-.01, 1.01), ylim=(-.01, 1.03), xlabel=xlabel, ylabel=ylabel)
        ax.set_title(title, loc="left", fontsize=15, color=INK, weight="bold", pad=14)
        if x == "recall":
            ax.axhline(rate, ls="--", color=RED, label=f"Prevalence {rate:.1%}")
            ax.step(frame[x], frame[y], where="post", color=TEAL, lw=2)
            ax.scatter(left["recall"], left["precision"], color=INK, zorder=5,
                       label="Selected cutoff")
        else:
            ax.plot([0, 1], [0, 1], "--", color=RED,
                    label="Chance" if x == "fpr" else "Perfect calibration")
            ax.plot(frame[x], frame[y], color=TEAL, lw=2,
                    marker="o" if x == "predicted" else None)
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.15)
        save(fig, name, title)

    top = pd.read_csv(source / "feature_importance.csv").head(10).iloc[::-1]
    labels = [re.sub(r"(?<!^)(?=[A-Z])", " ", k) for k in top.feature]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    bars = ax.barh(labels, top.mean_ap_drop, color=TEAL, height=.62)
    ax.bar_label(bars, fmt="%.3f", padding=4, color=INK)
    ax.margins(x=.2)
    ax.set_title("Which fields helped rank leavers?", loc="left", weight="bold", color=INK)
    ax.set_xlabel("Mean decrease in average precision after shuffling · training folds")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    save(fig, "feature_importance", "Top ten fields by permutation importance")

    rows = []
    for key in ("default", "selected"):
        values = info[key]
        stats = values["classification"]["Left"]
        rows.append(f"<tr><th>{key.title()} ({values['threshold']:.4f})</th>"
                    f"<td>{values['accuracy']:.2%}</td><td>{stats['precision']:.2%}</td>"
                    f"<td>{stats['recall']:.2%}</td><td>{stats['f1-score']:.3f}</td></tr>")
    (tn, fp), (fn, tp) = selected["confusion_matrix"]
    brier = policy["training_oof_brier"]
    text = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Attrition | Holdout evaluation</title>
<style>
body{{background:#edf3f5;color:{INK};font:17px/1.6 system-ui;margin:auto;max-width:960px}}
header,section{{background:white;padding:4%;margin:18px;border-radius:14px}}
header{{background:{INK};color:white}}h1,h2{{line-height:1.2}}img{{width:100%;height:auto}}
table{{width:100%;border-collapse:collapse}}td,th{{padding:10px;text-align:right;border-bottom:1px solid #dae3ea}}
th:first-child{{text-align:left}}div{{overflow:auto}}small{{font-size:14px}}
@media print{{img,table{{break-inside:avoid}}header{{color:black}}}}
</style><header>PHASE 7 &nbsp; / &nbsp; LOGISTIC REGRESSION
<h1>How well did the model identify leavers?</h1>
<p>At the selected cutoff, the model detected {tp} of {tp+fn} leavers.
It missed {fn} and incorrectly flagged {fp} of {tn+fp} stayers.</p>
<small>IBM fictional HR snapshot · {info['records']} held-out records · No forecast horizon</small></header>
<section><h2>Decision trade-off</h2>
<div><table><tr><th>Cutoff</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th></tr>
{''.join(rows)}</table></div>
<p>All precision, recall and F1 values refer to leavers. The cutoff maximized training
out-of-fold F1, weighting precision and recall equally. Both rows use the same probability model.</p>
{pictures[0]}</section>
<section><h2>Ranking and reliability</h2>
<p>ROC-AUC compares the ranking of leavers and stayers. Average precision (AP) summarizes
precision across recall levels. A constant score gives AP of {rate:.2%} here.</p>
{pictures[1]}{pictures[2]}
<p>Lower Brier scores mean smaller average squared probability errors.
Training out-of-fold scores were {brier['original']:.5f} for original probabilities
and {brier['sigmoid']:.5f} for sigmoid calibration. Selected method: {policy['method']}.
Each point below summarizes roughly one eighth of the holdout. Small groups are noisy.</p>
{pictures[3]}</section>
<section><h2>Model interpretation</h2>{pictures[4]}
<p>Each original field was shuffled ten times per validation fold for the base logistic
model. A larger decrease means that field helped the model rank departures. Related inputs
may substitute for each other. These values do not show direction or causality.</p>
<h2>Limitations</h2><p>Model selection used the same training pool as cutoff selection.
Phase 4 explored all records. This is an internal check on fictional data.
The results do not establish future performance, fairness or suitability for individual employment decisions.</p>
</section></html>"""
    (source / "evaluation_report.html").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    render()
