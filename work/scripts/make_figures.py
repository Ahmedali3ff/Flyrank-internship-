"""Render the README figures for the capstone from committed results.

Every number plotted here comes from the repository itself:
  * headline metrics and the confusion matrix  -> work/results/reproduction_check.json
    (its `recorded_in_notebook` block holds the recorded run from
     work/notebooks/capstone.ipynb; the rest of the file is a fresh re-run)
  * standardised coefficients                  -> work/results/logistic_coefficients.json
  * target distribution                        -> data/raw/content_refresh_anonymized.csv

Usage:
    python work/scripts/reproduce_capstone.py   # refresh the results files
    python work/scripts/make_figures.py         # render work/figures/*.png|gif
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "work" / "results"
FIGURES = REPO_ROOT / "work" / "figures"
DATA_PATH = REPO_ROOT / "data" / "raw" / "content_refresh_anonymized.csv"

INK = "#0f172a"
MUTED = "#64748b"
GRID = "#e2e8f0"
TEAL = "#0f766e"
AMBER = "#b45309"
SLATE = "#94a3b8"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def tidy(ax, title, subtitle=None, source=None):
    """Shared frame: no top/right spines, light grid, left-aligned titles."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.yaxis.grid(True, color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold", color=INK,
                 pad=26 if subtitle else 12)
    if subtitle:
        ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, fontsize=10.5,
                color=MUTED, va="bottom", ha="left")
    if source:
        ax.figure.text(0.012, 0.015, source, fontsize=8.5, color=MUTED)


def load():
    check = json.loads((RESULTS / "reproduction_check.json").read_text())
    recorded = check["recorded_in_notebook"]
    coefs = json.loads((RESULTS / "logistic_coefficients.json").read_text())
    return check, recorded, coefs


def fig_validation_gap(recorded):
    random_auc = recorded["random_split"]["roc_auc"]
    grouped_auc = recorded["grouped"]["roc_auc"]
    gap = random_auc - grouped_auc

    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    labels = ["Random 80/20 split", "Client-grouped split\n(whole clients held out)"]
    values = [random_auc, grouped_auc]
    colors = [AMBER, TEAL]
    bars = ax.bar(labels, [v - 0.5 for v in values], bottom=0.5, width=0.42,
                  color=colors, zorder=3)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.012, f"{value:.4f}",
                ha="center", va="bottom", fontsize=15, fontweight="bold", color=INK)

    ax.set_ylim(0.5, 1.0)
    ax.set_xlim(-0.62, 1.78)
    ax.set_ylabel("ROC-AUC on the test set")
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

    # Dashed reference line at the optimistic score, with the drop called out.
    ax.axhline(random_auc, color=MUTED, linestyle=(0, (4, 4)), linewidth=1.1, zorder=4)
    arrow = FancyArrowPatch((1.34, random_auc), (1.34, grouped_auc),
                            arrowstyle="<|-|>", mutation_scale=12, linewidth=1.3,
                            color=INK, zorder=5)
    ax.add_patch(arrow)
    ax.text(1.40, (random_auc + grouped_auc) / 2, f"\u2212{gap:.4f}\nROC-AUC",
            ha="left", va="center", fontsize=11, color=INK, fontweight="bold")
    ax.text(1.40, random_auc + 0.012, "random split", ha="left", va="bottom",
            fontsize=9.5, color=MUTED)

    tidy(ax, "Holding clients out of the test set costs 0.06 ROC-AUC",
         "Same model, same 28 features, same seed. The grouped number is the one to trust.",
         "Logistic regression \u00b7 GroupShuffleSplit by client_id, seed 42 \u00b7 "
         "23,837 train / 6,163 test observations \u00b7 25 / 7 clients \u00b7 0 overlap\n"
         "Source: work/notebooks/capstone.ipynb (recorded run) \u00b7 y-axis starts at 0.5")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.80, bottom=0.20)
    fig.savefig(FIGURES / "validation-gap.png", dpi=200)
    plt.close(fig)


def fig_results_by_metric(recorded):
    metrics = [("ROC-AUC", "roc_auc"), ("Accuracy", "accuracy"), ("Precision", "precision"),
               ("Recall", "recall"), ("F1", "f1")]
    names = [m[0] for m in metrics]
    model_vals = [recorded["grouped"][m[1]] for m in metrics]
    base_vals = [recorded["baseline"][m[1]] for m in metrics]

    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    x = range(len(names))
    width = 0.36
    b1 = ax.bar([i - width / 2 for i in x], base_vals, width,
                label="Majority-class baseline", color=SLATE, zorder=3)
    b2 = ax.bar([i + width / 2 for i in x], model_vals, width,
                label="Logistic regression (client-grouped)", color=TEAL, zorder=3)
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                    f"{bar.get_height():.2f}", ha="center", va="bottom",
                    fontsize=10, color=INK)

    ax.set_xticks(list(x))
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score on the grouped test set")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13),
              ncol=2, fontsize=10)
    tidy(ax, "The model beats the majority baseline on every metric except recall",
         "Baseline recall is 1.00 by construction: it predicts \"declining\" for every row.",
         "n = 6,163 test observations (3,149 declining / 3,014 not) \u00b7 "
         "Source: work/notebooks/capstone.ipynb (recorded run)")
    fig.subplots_adjust(left=0.085, right=0.98, top=0.80, bottom=0.24)
    fig.savefig(FIGURES / "results-by-metric.png", dpi=200)
    plt.close(fig)


def fig_confusion(recorded):
    cm = recorded["confusion_matrix"]
    tn, fp, fn, tp = cm["tn"], cm["fp"], cm["fn"], cm["tp"]
    grid = [[tn, fp], [fn, tp]]
    row_totals = [tn + fp, fn + tp]

    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    shades = {(0, 0): "#ccfbf1", (0, 1): "#fef3c7", (1, 0): "#fef3c7", (1, 1): "#99f6e4"}
    for i in range(2):
        for j in range(2):
            ax.add_patch(plt.Rectangle((j, 1 - i), 1, 1, facecolor=shades[(i, j)],
                                       edgecolor="white", linewidth=3, zorder=2))
            value = grid[i][j]
            ax.text(j + 0.5, 1 - i + 0.58, f"{value:,}", ha="center", va="center",
                    fontsize=22, fontweight="bold", color=INK, zorder=3)
            ax.text(j + 0.5, 1 - i + 0.32, f"{value / row_totals[i]:.1%} of actuals",
                    ha="center", va="center", fontsize=9.5, color=MUTED, zorder=3)

    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5])
    ax.set_xticklabels(["Predicted\nnot declining", "Predicted\ndeclining"])
    ax.set_yticks([1.5, 0.5])
    ax.set_yticklabels(["Actually\nnot declining", "Actually\ndeclining"])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    tidy(ax, "Confusion matrix \u2014 client-grouped test set",
         "986 declining pages missed; 517 false alarms out of 6,163.",
         "Source: work/notebooks/capstone.ipynb (recorded run)")
    fig.subplots_adjust(left=0.20, right=0.97, top=0.80, bottom=0.14)
    fig.savefig(FIGURES / "confusion-matrix.png", dpi=200)
    plt.close(fig)


def fig_top_signals(coefs):
    top = coefs[:10][::-1]
    names = [c["feature"] for c in top]
    values = [c["coefficient"] for c in top]
    colors = [TEAL if v > 0 else AMBER for v in values]

    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    ax.barh(names, values, color=colors, height=0.62, zorder=3)
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xlim(-90, 90)
    ax.axvline(0, color=MUTED, linewidth=1)
    for y, value in enumerate(values):
        if abs(value) > 10:
            # The two dominant bars run to the axis edge; label them just inside
            # the zero line so they never crowd the tick labels.
            ax.annotate(f"{value:+.2f}", xy=(0, y), xytext=(8 if value > 0 else -8, 0),
                        textcoords="offset points", va="center",
                        ha="left" if value > 0 else "right", fontsize=9.5,
                        color="white", fontweight="bold")
        else:
            ax.annotate(f"{value:+.2f}", xy=(value, y), xytext=(7 if value > 0 else -7, 0),
                        textcoords="offset points", va="center",
                        ha="left" if value > 0 else "right", fontsize=9.5, color=INK)

    ax.set_xlabel("Standardised logistic-regression coefficient (symmetric log scale)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.9)
    ax.yaxis.grid(False)
    tidy(ax, "Recent versus previous impressions dominate the model",
         "Positive pushes toward \"declining\". Two impression features dwarf the rest (symlog axis).",
         "Top 10 of 28 features by absolute coefficient \u00b7 "
         "Source: work/results/logistic_coefficients.json")
    fig.subplots_adjust(left=0.235, right=0.96, top=0.80, bottom=0.15)
    fig.savefig(FIGURES / "model-signals.png", dpi=200)
    plt.close(fig)


def fig_target_distribution():
    df = pd.read_csv(DATA_PATH, usecols=["trend_direction"])
    declining = int((df["trend_direction"].astype(str).str.lower() == "down").sum())
    total = int(len(df))
    not_declining = total - declining

    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    bars = ax.bar(["Declining", "Not declining"], [declining, not_declining],
                  color=[TEAL, SLATE], width=0.45, zorder=3)
    for bar, value in zip(bars, [declining, not_declining]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 250,
                f"{value:,}  ({value / total:.2%})", ha="center", va="bottom",
                fontsize=11.5, fontweight="bold", color=INK)
    ax.set_ylim(0, max(declining, not_declining) * 1.22)
    ax.set_ylabel("Observations")
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    tidy(ax, "The target is close to balanced",
         f"{total:,} anonymized content observations, 44 columns, 32 clients.",
         "Source: data/raw/content_refresh_anonymized.csv")
    fig.subplots_adjust(left=0.145, right=0.98, top=0.78, bottom=0.16)
    fig.savefig(FIGURES / "target-distribution.png", dpi=200)
    plt.close(fig)


def fig_validation_gap_gif(recorded):
    from matplotlib.animation import FuncAnimation, PillowWriter

    random_auc = recorded["random_split"]["roc_auc"]
    grouped_auc = recorded["grouped"]["roc_auc"]
    gap = random_auc - grouped_auc
    frames, hold = 26, 14

    fig, ax = plt.subplots(figsize=(8.0, 4.2))

    def draw(step):
        ax.clear()
        progress = min(1.0, step / frames)
        eased = 1 - (1 - progress) ** 3
        values = [0.5 + (random_auc - 0.5) * eased, 0.5 + (grouped_auc - 0.5) * eased]
        bars = ax.bar(["Random 80/20 split", "Client-grouped split\n(whole clients held out)"],
                      [v - 0.5 for v in values], bottom=0.5, width=0.42,
                      color=[AMBER, TEAL], zorder=3)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.012, f"{value:.4f}",
                    ha="center", va="bottom", fontsize=15, fontweight="bold", color=INK)
        ax.set_ylim(0.5, 1.0)
        ax.set_xlim(-0.6, 1.6)
        ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.set_ylabel("ROC-AUC")
        subtitle = ("Same model, same 28 features, same seed." if progress < 1
                    else f"The honest number is {gap:.4f} lower.")
        tidy(ax, "Random split vs client-grouped validation", subtitle,
             "Source: work/notebooks/capstone.ipynb (recorded run)")
        fig.subplots_adjust(left=0.10, right=0.98, top=0.80, bottom=0.20)

    anim = FuncAnimation(fig, draw, frames=frames + hold, interval=60)
    anim.save(FIGURES / "validation-gap.gif", writer=PillowWriter(fps=14), dpi=110)
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    check, recorded, coefs = load()
    fig_validation_gap(recorded)
    fig_results_by_metric(recorded)
    fig_confusion(recorded)
    fig_top_signals(coefs)
    fig_target_distribution()
    try:
        fig_validation_gap_gif(recorded)
    except Exception as exc:  # pillow missing -> skip the animation, keep the PNGs
        print(f"Skipped GIF: {exc}")
    for path in sorted(FIGURES.iterdir()):
        print(f"{path.name:32} {path.stat().st_size / 1024:7.1f} KB")


if __name__ == "__main__":
    main()
