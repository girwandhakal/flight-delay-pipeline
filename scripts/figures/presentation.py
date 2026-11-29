"""Generate the remaining CS 523 slide assets from the repository root."""

from datetime import date
import json
from pathlib import Path

import matplotlib
from scripts.common.config import read_config
from scripts.figures.notebook_data import notebook_table

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402


ROOT = Path(__file__).resolve().parents[2]
EDA_OUTPUT = ROOT / "results" / "figures" / "eda_gallery"
REPORT_OUTPUT = ROOT / "results" / "figures" / "report_figures"
INK = "#142a40"
ACCENT = "#18786e"
LIGHT = "#e4f2ef"
MUTED = "#455d70"


def airport_delays():
    airports = ["DFW", "DEN", "ATL"]
    summary = notebook_table("eda_bts", "Delays by Airline & Airport", "ATL")
    rates = [float(summary[airport][-1]) for airport in airports]
    settings = read_config(ROOT / "config.json")["datasets"]["bts"]
    start, end = (date.fromisoformat(settings[key] + "-01") for key in ("start_month", "end_month"))
    fig, ax = plt.subplots(figsize=(8.5, 4.4), layout="constrained")
    bars = ax.barh(airports, rates, height=0.54, color=ACCENT, zorder=3)
    ax.bar_label(bars, labels=[f"{rate:.2f}%" for rate in rates],
                 padding=9, fontsize=17, fontweight="bold", color=INK)
    ax.invert_yaxis()
    ax.set(xlim=(0, 33), xticks=[0, 10, 20, 30])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_title("Arrival delay rates by origin", loc="left", fontsize=22, pad=18, weight="bold")
    ax.set_xlabel(f"Flights arriving 15+ minutes late  ·  {start:%b %Y}–{end:%b %Y}", fontsize=13, labelpad=10)
    ax.tick_params(axis="both", length=0, labelsize=14, colors=MUTED, pad=8)
    ax.grid(axis="x", color="#d8e2e9")
    ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
    return fig


def pipeline():
    stages = [
        ("Bronze", "Download raw flight\nrecords, airport\nweather observations,\nforecasts, and\nadvisories."),
        ("Silver", "Remove duplicate\nrecords, validate\ntimestamps, and flag\ninvalid weather\nreadings."),
        ("Gold", "Build schedule, weather,\nand aircraft rotation\nfeatures using data\navailable by scheduled\ndeparture.\n\nSplit flights by date."),
        ("Modeling", "Train four classifiers.\n\nUse validation flights\nto choose each model’s\nalert threshold."),
        ("Evaluation", "Score later flights with\nthe saved models and\nthresholds.\n\nCompare test\nperformance and\nmeasure what each\nfeature group adds."),
    ]
    fig, ax = plt.subplots(figsize=(16, 5.2))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.98)
    ax.set_axis_off()
    for index, (title, detail) in enumerate(stages):
        x = 0.005 + index * 0.20
        ax.add_patch(FancyBboxPatch((x, 0.07), 0.185, 0.86, boxstyle="round,pad=0.003,rounding_size=0.012",
                                    facecolor=LIGHT if title == "Gold" else "#edf2f6",
                                    edgecolor="none"))
        ax.text(x + 0.012, 0.86, title, va="top", color=INK, fontsize=25, weight="bold")
        ax.text(x + 0.012, 0.68, detail, va="top", color=MUTED, fontsize=15, linespacing=1.30)
    for x in (0.19, 0.39, 0.59, 0.79):
        ax.annotate("", xy=(x + 0.016, 0.50), xytext=(x, 0.50),
                    arrowprops={"arrowstyle": "->", "color": ACCENT, "lw": 2})
    return fig


def departure_cutoff():
    fig, ax = plt.subplots(figsize=(11, 3.65))
    fig.subplots_adjust(left=0.025, right=0.975, bottom=0.03, top=0.97)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    start, departure, arrival = 0.12, 0.55, 0.89
    ax.annotate("", xy=(0.98, 0.50), xytext=(0.04, 0.50),
                arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 2})
    ax.plot([start, departure], [0.68, 0.68], color=ACCENT, linewidth=8, solid_capstyle="butt")
    ax.text((start + departure) / 2, 0.78, "Surface weather lookup", ha="center",
            color=ACCENT, fontsize=17, weight="bold")
    ax.vlines(start, 0.50, 0.65, linewidth=1, color=ACCENT, linestyles="dotted")
    ax.text(start, 0.58, "−120 min", ha="center", va="center", color=INK, fontsize=12,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
    ax.vlines(departure, 0.32, 0.88, linewidth=2, color=ACCENT, linestyles="dashed")
    ax.scatter([departure, arrival], [0.50, 0.50], color=[ACCENT, INK], s=100, zorder=4)
    ax.text(departure + 0.02, 0.79, "Scheduled departure", color=INK, fontsize=17, weight="bold")
    ax.text(departure + 0.02, 0.67, "0 min · Score delay risk", color=ACCENT, fontsize=14)
    ax.text(arrival, 0.39, "Scheduled arrival", ha="center", va="top", color=INK, fontsize=15, weight="bold")
    ax.text(0.06, 0.35, "Use the inbound outcome if the aircraft\nhas reached its gate by departure.",
            va="top", color=MUTED, fontsize=14, linespacing=1.4)
    ax.text(0.06, 0.095, "Use a destination forecast issued by departure and valid at scheduled arrival.",
            va="center", color=ACCENT, fontsize=14, weight="bold")
    return fig


def model_results():
    results = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))
    models = results["flight_delay"]["test"]["models"]
    labels = {
        "logistic_regression": "Logistic regression",
        "class_weighted_logistic_regression": "Class-weighted logistic",
        "random_forest": "Random forest",
        "multilayer_perceptron": "Multilayer perceptron",
    }
    metrics = ["pr_auc", "f1", "accuracy", "precision", "recall"]
    scores = [[models[key]["metrics_at_selected_threshold"][metric] for metric in metrics] for key in labels]
    rows = [[label, *(f"{value:.4f}" for value in values)] for label, values in zip(labels.values(), scores)]
    fig, ax = plt.subplots(figsize=(11, 3.5))
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.035, top=0.965)
    ax.set_axis_off()
    table = ax.table(
        cellText=rows, colLabels=["Model", "PR-AUC", "F1", "Accuracy", "Precision", "Recall"],
        cellLoc="center", colWidths=[0.31, 0.138, 0.138, 0.138, 0.138, 0.138], bbox=[0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(16)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(INK if row == 0 else ("#edf2f6" if row % 2 else "#f6f8fa"))
        cell.get_text().set_color("white" if row == 0 else INK)
        if column == 0:
            cell.get_text().set_ha("left")
        if row == 0:
            cell.get_text().set_weight("bold")
    for column, values in enumerate(zip(*scores), start=1):
        best = table[values.index(max(values)) + 1, column]
        best.set_facecolor(LIGHT)
        best.get_text().set_color(ACCENT)
        best.get_text().set_weight("bold")
    return fig


def main():
    assets = {
        EDA_OUTPUT / "slide03_airport_delay_rates.png": airport_delays,
        REPORT_OUTPUT / "slide04_pyspark_pipeline.png": pipeline,
        REPORT_OUTPUT / "slide05_departure_cutoff.png": departure_cutoff,
        REPORT_OUTPUT / "slide07_model_results.png": model_results,
    }
    for path, build_figure in assets.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        fig = build_figure()
        fig.savefig(path, dpi=220, facecolor="white")
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()
