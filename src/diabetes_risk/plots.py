"""Draw every figure from the saved results, without retraining anything.

Usage: python -m diabetes_risk.plots
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import shap
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import precision_recall_curve, roc_curve

from .config import ARTIFACTS, FIGURES
from .data import read_json
from .eda import AGE_LABELS, BMI_LABELS
from .models import LABELS, TUNED

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
STYLE = {
    "figure.dpi": 130, "figure.facecolor": "white", "font.size": 10, "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": MUTED, "axes.titlecolor": INK, "axes.titlelocation": "left",
    "axes.titleweight": "bold", "axes.titlesize": 11, "axes.axisbelow": True,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
    "lines.linewidth": 2, "legend.frameon": False, "figure.constrained_layout.use": True,
}  # fmt: skip


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


def leakage() -> None:
    panels = [("recall", "Recall (diabetic class)"), ("roc_auc", "ROC-AUC")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, (metric, title) in zip(axes, panels, strict=True):
        for i, m in enumerate(TUNED[::-1]):
            r = read_json(f"audit_{m}")
            a, b = r["leaky"][metric], r["honest"][metric]
            ax.plot([a, b], [i, i], color="#cccccc", zorder=1)
            ax.scatter(
                a, i, s=70, color=ORANGE, zorder=2, label="Original (leaky)" if i == 0 else ""
            )
            ax.scatter(
                b, i, s=70, color=BLUE, zorder=2, label="Split first (honest)" if i == 0 else ""
            )
            ax.annotate(f"{a:.2f}", (a, i), (0, 8), textcoords="offset points", ha="center")
            if abs(a - b) > 0.03:
                ax.annotate(f"{b:.2f}", (b, i), (0, 8), textcoords="offset points", ha="center")
        ax.set(title=title, xlim=(0.2 if metric == "recall" else 0.5, 1.04), ylim=(-0.5, 3.6))
        ax.set_yticks(range(4), [LABELS[m] for m in TUNED[::-1]])
        ax.grid(axis="y", visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(fig, "leakage")


def prevalence() -> None:
    data = read_json("eda")["prevalence"]
    titles = {"Age": "Age group", "BMI": "BMI", "GenHlth": "Self-rated health",
              "Income": "Household income (US$)"}  # fmt: skip
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), sharey=True)
    for ax, (key, title) in zip(axes.flat, titles.items(), strict=True):
        rows = data[key]
        rates = [100 * r["rate"] for r in rows]
        bars = ax.bar([r["level"] for r in rows], rates, color=BLUE, width=0.72)
        ax.bar_label(bars, fmt="%.0f", color=INK, fontsize=9, padding=2)
        ax.set(title=title, ylim=(0, 44))
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", labelrotation=45 if key == "Age" else 0, labelsize=8.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("% with (pre)diabetes")
    save(fig, "prevalence")


def bmi_by_age() -> None:
    grid = np.array(read_json("eda")["prevalence"]["bmi_by_age"], dtype=float) * 100
    fig, ax = plt.subplots(figsize=(10.5, 4))
    im = ax.imshow(grid, cmap=BLUES, aspect="auto", vmin=0, origin="lower")
    for (r, c), v in np.ndenumerate(grid):
        if not np.isnan(v):
            color = "white" if v > np.nanmax(grid) * 0.5 else INK
            ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=9, color=color)
    ax.set_xticks(range(len(AGE_LABELS)), AGE_LABELS)
    ax.set_yticks(range(len(BMI_LABELS)), BMI_LABELS)
    ax.set(title="% with (pre)diabetes by age and BMI", xlabel="Age group", ylabel="BMI")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="%").outline.set_visible(False)
    save(fig, "bmi_by_age")


def association() -> None:
    rows = read_json("eda")["association"][::-1]
    fig, ax = plt.subplots(figsize=(8, 6.4))
    bars = ax.barh([r["feature"] for r in rows], [r["cramers_v"] for r in rows], color=BLUE,
                   height=0.7)  # fmt: skip
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set(title="Strength of association with diabetes", xlabel="Cramér's V", xlim=(0, 0.34))
    ax.grid(axis="y", visible=False)
    save(fig, "association")


def odds_ratios() -> None:
    rows = read_json("eda")["odds_ratios"][::-1]
    x = np.array([r["odds_ratio"] for r in rows])
    err = np.array([[r["odds_ratio"] - r["low"], r["high"] - r["odds_ratio"]] for r in rows]).T
    fig, ax = plt.subplots(figsize=(8.5, 6.6))
    ax.axvline(1, color=MUTED, lw=1)
    ax.errorbar(x, range(len(rows)), xerr=err, fmt="o", color=BLUE, ms=6, lw=1.6)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 0.75, 1, 1.5, 2, 3, 4], ["0.5", "0.75", "1", "1.5", "2", "3", "4"])
    ax.minorticks_off()
    ax.set_yticks(range(len(rows)), [r["feature"] for r in rows])
    ax.set(title="Mutually adjusted odds ratios (95% CI)", xlabel="Odds ratio, log scale")
    ax.grid(axis="y", visible=False)
    save(fig, "odds_ratios")


def model_comparison() -> None:
    models = read_json("final")["models"]
    order = sorted(models, key=lambda m: models[m]["test"]["pr_auc"])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    for ax, metric, title in zip(axes, ["roc_auc", "pr_auc"], ["ROC-AUC", "PR-AUC"], strict=True):
        for i, m in enumerate(order):
            t = models[m]["test"]
            ax.plot(t[f"{metric}_ci"], [i, i], color=BLUE, lw=2)
            ax.scatter(t[metric], i, s=55, color=BLUE, zorder=3)
            ax.annotate(f"{t[metric]:.3f}", (t[metric], i), (0, 7), textcoords="offset points",
                        ha="center", fontsize=9)  # fmt: skip
        ax.set(title=f"{title}, test set (95% CI)", ylim=(-0.5, len(order) - 0.3))
        ax.set_yticks(range(len(order)), [LABELS[m] for m in order])
        ax.grid(axis="y", visible=False)
    save(fig, "model_comparison")


def curves() -> None:
    final = read_json("final")
    champion = final["champion"]
    d = np.load(ARTIFACTS / "test_predictions.npz")
    y, p = d["y"], d[champion]
    points = {"balanced": ("o", "Balanced"), "screening": ("s", "Screening")}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    fpr, tpr, _ = roc_curve(y, p)
    axes[0].plot(fpr, tpr, color=BLUE)
    axes[0].plot([0, 1], [0, 1], color="#bbbbbb", lw=1)
    axes[0].set(title="ROC curve", xlabel="False positive rate", ylabel="Recall")
    precision, recall, _ = precision_recall_curve(y, p)
    axes[1].plot(recall[:-20], precision[:-20], color=BLUE)
    axes[1].axhline(y.mean(), color="#bbbbbb", lw=1)
    axes[1].text(0.02, y.mean() + 0.015, "No skill", color=MUTED, fontsize=9)
    axes[1].set(title="Precision-recall curve", xlabel="Recall", ylabel="Precision", ylim=(0, 1))
    for key, (marker, label) in points.items():
        s = final["models"][champion][key]
        style = dict(marker=marker, s=75, color=ORANGE, edgecolor="white", zorder=3)
        axes[0].scatter(1 - s["specificity"], s["recall"], **style)
        axes[0].annotate(label, (1 - s["specificity"], s["recall"]), (10, -10),
                         textcoords="offset points")  # fmt: skip
        axes[1].scatter(s["recall"], s["precision"], **style)
        axes[1].annotate(label, (s["recall"], s["precision"]), (8, 6), textcoords="offset points")
    cal = final["calibration"]
    top = max(*cal["observed"], *cal["predicted"]) * 1.08
    axes[2].plot([0, top], [0, top], color="#bbbbbb", lw=1)
    axes[2].plot(cal["predicted"], cal["observed"], color=BLUE, marker="o", ms=7)
    axes[2].set(title="Calibration (deciles)", xlabel="Mean predicted probability",
                ylabel="Observed rate")  # fmt: skip
    save(fig, "champion_curves")


def confusion() -> None:
    final = read_json("final")
    model = final["models"][final["champion"]]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9))
    for ax, key in zip(axes, ["balanced", "screening"], strict=True):
        cm = np.array(model[key]["confusion"])
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
        for (r, c), v in np.ndenumerate(cm):
            ax.text(c, r, f"{v:,}\n{share[r, c]:.0%} of row", ha="center", va="center",
                    color="white" if share[r, c] > 0.45 else INK)  # fmt: skip
        ax.set_xticks([0, 1], ["No diabetes", "Diabetes"])
        ax.set_yticks([0, 1], ["No diabetes", "Diabetes"])
        ax.set(title=f"{key.capitalize()} (threshold {model[key]['threshold']:.2f})",
               xlabel="Predicted", ylabel="Actual")  # fmt: skip
        ax.grid(False)
    save(fig, "confusion_matrices")


def learning_curve() -> None:
    d = read_json("experiment_learning_curve")
    n = [int(k) for k in d]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.errorbar(n, [v["pr_auc"] for v in d.values()], yerr=[v["pr_auc_std"] for v in d.values()],
                color=BLUE, marker="o", ms=7, elinewidth=1.4)  # fmt: skip
    ax.set_xscale("log")
    ax.set_xticks(n, [f"{v / 1000:.0f}k" for v in n])
    ax.minorticks_off()
    ax.set(title="Diminishing returns from more rows (LightGBM, 5-fold CV ± SD)",
           xlabel="Training rows", ylabel="PR-AUC")  # fmt: skip
    save(fig, "learning_curve")


def subgroups() -> None:
    rows = read_json("final")["subgroups"][::-1]
    names = [f"{r['variable']}: {r['group']}" for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True)
    for i, r in enumerate(rows):
        axes[0].scatter(r["screening"]["recall"], i, s=60, color=BLUE)
        axes[0].annotate(f"{r['screening']['recall']:.2f}", (r["screening"]["recall"], i), (0, 7),
                         textcoords="offset points", ha="center", fontsize=9)  # fmt: skip
        axes[1].scatter(r["prevalence"], i, s=60, color=ORANGE, label="Observed" if i == 0 else "")
        axes[1].scatter(r["mean_predicted"], i, s=130, facecolor="none", edgecolor=BLUE,
                        linewidth=2, label="Mean predicted" if i == 0 else "")  # fmt: skip
    axes[0].set(title="Recall at the screening threshold", xlim=(0.3, 1.02))
    axes[1].set(title="Diabetes rate", xlim=(0, None))
    axes[0].set_yticks(range(len(rows)), names)
    axes[0].set_ylim(-0.5, len(rows) - 0.3)
    axes[1].legend(loc="lower right")
    for ax in axes:
        ax.grid(axis="y", visible=False)
    save(fig, "subgroups")


def shap_summary() -> None:
    d = np.load(ARTIFACTS / "shap.npz")
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#cfcfcf", "#ec4647"])
    with plt.rc_context({"figure.constrained_layout.use": False}):
        shap.summary_plot(d["values"], d["X"], feature_names=list(d["columns"]),
                          max_display=15, show=False, cmap=cmap, plot_size=(9, 6))  # fmt: skip
        fig = plt.gcf()
        fig.axes[0].set_xlabel("SHAP value (effect on the log-odds of diabetes)")
        fig.tight_layout()
        save(fig, "shap_summary")


FIGURE_FUNCTIONS = [leakage, prevalence, bmi_by_age, association, odds_ratios, model_comparison,
                    curves, confusion, learning_curve, subgroups, shap_summary]  # fmt: skip


def main() -> None:
    with plt.rc_context(STYLE):
        for draw in FIGURE_FUNCTIONS:
            draw()


if __name__ == "__main__":
    main()
