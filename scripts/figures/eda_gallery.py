"""Export selected notebook plots and draw two presentation alternatives."""

from base64 import b64decode
import json

from scripts.figures.notebook_data import notebook_table
from scripts.figures.presentation import ACCENT, EDA_OUTPUT, INK, MUTED, ROOT, PercentFormatter, plt


NOTEBOOK_PLOTS = {
    "eda_bts": {
        "Daily Delay Trends": "bts_daily_delay_trend.png",
        "Departure Timing": "bts_weekday_hour_heatmap.png",
        "Distance & Scheduled Duration": "bts_distance_duration.png",
    },
    "eda_weather": {
        "Distribution of air temperature": "noaa_air_temperature.png",
        "Distribution of wind speed": "noaa_wind_speed.png",
    },
    "eda_weather_forecasts": {
        "Distribution of ceiling height": "taf_ceiling_height.png",
        "Distribution of forecast segment duration": "taf_segment_duration.png",
    },
    "eda_enroute_weather": {
        "Spatial footprint of convective advisories": "sigmet_geographic_centers.png",
        "Distribution of convective cloud tops": "sigmet_cloud_tops.png",
        "Distribution of active duration": "sigmet_advisory_duration.png",
    },
}


def export_notebook_plots():
    for notebook, plots in NOTEBOOK_PLOTS.items():
        path = ROOT / "notebooks" / f"{notebook}.ipynb"
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        for heading, filename in plots.items():
            for index, cell in enumerate(cells):
                if cell["cell_type"] == "markdown" and "".join(cell["source"]).split("\n")[0] == f"## {heading}":
                    outputs = cells[index + 1]["outputs"]
                    images = [output["data"]["image/png"] for output in outputs
                              if "image/png" in output.get("data", {})]
                    image, = images
                    (EDA_OUTPUT / filename).write_bytes(b64decode("".join(image), validate=True))
                    break
            else:
                raise ValueError(f"Missing saved plot in {notebook}: {heading}")


def report_mix():
    total = int(notebook_table("eda_weather", "Dataset size and date range", "Rows")["Rows"][0])
    reports = notebook_table("eda_weather", "Report types", "FM-15")
    routine, special = (int(reports[kind][0]) for kind in ("FM-15", "FM-16"))
    counts = [routine, special, total - routine - special]
    labels = ["Routine (FM-15)", "Special (FM-16)", "Other report types"]
    fig, ax = plt.subplots(figsize=(8.5, 4.4), layout="constrained")
    wedges, _ = ax.pie(counts, colors=[ACCENT, "#83b9b1", "#d8e2e9"], startangle=90,
                      wedgeprops={"width": 0.36, "edgecolor": "white", "linewidth": 1.5})
    ax.text(0, 0, f"{total / 1_000_000:.2f}M\nraw reports", ha="center", va="center", color=INK,
            fontsize=16, fontweight="bold")
    legend = [f"{label}  {count / total:.1%}" for label, count in zip(labels, counts)]
    ax.legend(wedges, legend, loc="center left", bbox_to_anchor=(0.99, 0.49),
              frameon=False, fontsize=12, labelcolor=MUTED)
    ax.set_title("NOAA airport report types", color=INK, fontsize=19, fontweight="bold")
    return fig


def forecast_hazards():
    labels = ["Low ceiling or visibility", "Thunderstorms", "Wind shear", "Freezing precipitation"]
    summary = notebook_table("eda_weather_forecasts", "Forecast condition and hazard rates", "ifr")
    rates = [float(summary[key][-1]) for key in ("ifr", "thunderstorm", "wind_shear", "freezing_precip")]
    fig, ax = plt.subplots(figsize=(8.5, 4.4), layout="constrained")
    ax.hlines(labels, 0, rates, color="#83b9b1", linewidth=3)
    ax.scatter(rates, labels, s=125, color=ACCENT, zorder=3)
    for label, rate in zip(labels, rates):
        ax.annotate(f"{rate:.2f}%", (rate, label), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=13, fontweight="bold", color=INK)
    ax.invert_yaxis()
    ax.set(xlim=(0, 13.2), ylim=(3.5, -0.5))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_title("Conditions flagged in terminal forecasts", loc="left", color=INK,
                 fontsize=17, fontweight="bold", pad=12)
    ax.set_xlabel("Share of valid forecast segments", color=MUTED, fontsize=12)
    ax.tick_params(axis="both", length=0, labelsize=12, colors=MUTED, pad=6)
    ax.grid(axis="x", color="#d8e2e9")
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
    return fig


def main():
    EDA_OUTPUT.mkdir(parents=True, exist_ok=True)
    export_notebook_plots()
    for filename, build_chart in [("noaa_report_types.png", report_mix),
                                  ("taf_flagged_conditions_dot_plot.png", forecast_hazards)]:
        chart = build_chart()
        chart.savefig(EDA_OUTPUT / filename, dpi=220, facecolor="white")
        plt.close(chart)


if __name__ == "__main__":
    main()
