"""Generate slide charts from the surface weather, TAF, and SIGMET EDA."""

from collections import Counter
from datetime import UTC, datetime

import pandas as pd

from scripts.common.config import read_config
from scripts.enroute_weather.clean_sigmets import read_archive
from scripts.figures.notebook_data import notebook_table
from scripts.figures.presentation import ACCENT, EDA_OUTPUT, INK, MUTED, ROOT, PercentFormatter, plt


def bar_chart(labels, rates, title, axis_label):
    fig, ax = plt.subplots(figsize=(8.5, 4.4), layout="constrained")
    bars = ax.barh(labels, rates, height=0.52, color=ACCENT, zorder=3)
    ax.bar_label(bars, labels=[f"{rate:.2f}%" for rate in rates], padding=8,
                 fontsize=16, fontweight="bold", color=INK)
    ax.invert_yaxis()
    ax.set(xlim=(0, max(rates) * 1.24))
    ax.set_title(title, loc="left", fontsize=21, fontweight="bold", color=INK, pad=13)
    ax.set_xlabel(axis_label, fontsize=12, color=MUTED, labelpad=8)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.tick_params(axis="both", length=0, labelsize=13, colors=MUTED, pad=6)
    ax.grid(axis="x", color="#d8e2e9")
    ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
    return fig


def sigmet_volume():
    config = read_config(ROOT / "config.json")
    bts = config["datasets"]["bts"]
    dates = pd.period_range(bts["start_month"], bts["end_month"], freq="M")
    directory = ROOT / config["datasets"]["sigmets"]["bronze_directory"]
    counts = Counter()
    for month in dates:
        first, following = month.start_time, (month + 1).start_time
        path = directory / f"{first:%Y%m%d}-{following:%Y%m%d}.kml"
        for _, issue, *_ in read_archive(str(path)):
            issued = datetime.fromtimestamp(issue, UTC)
            if (issued.year, issued.month) == (month.year, month.month):
                counts[month] += 1

    values = [counts[month] for month in dates]
    fig, ax = plt.subplots(figsize=(9.6, 4.4), layout="constrained")
    bars = ax.bar(range(len(dates)), values, color=ACCENT, zorder=3)
    ticks = list(range(0, len(dates), max(1, (len(dates) - 1) // 6)))
    ax.set_xticks(ticks, dates[ticks].strftime("%b ’%y"))
    peak = max(values)
    ax.bar_label(bars, labels=[f"{value:,}" if value == peak else "" for value in values],
                 padding=6, fontsize=16, fontweight="bold", color=INK)
    ax.set_ylim(0, peak * 1.18)
    ax.set_title("Domestic convective advisories by month", loc="left", fontsize=21,
                 fontweight="bold", color=INK, pad=13)
    ax.set_xlabel("Issue month (UTC)", fontsize=12, color=MUTED, labelpad=8)
    ax.set_ylabel("Advisory polygons", fontsize=12, color=MUTED, labelpad=8)
    ax.tick_params(axis="both", length=0, labelsize=12, colors=MUTED, pad=6)
    ax.grid(axis="y", color="#d8e2e9")
    ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
    print(f"{dates[0]}–{dates[-1]} SIGMET polygons: {sum(values):,}")
    return fig


def main():
    EDA_OUTPUT.mkdir(parents=True, exist_ok=True)
    surface = notebook_table("eda_weather", "Number of missing values", "HourlyWindGustSpeed")
    fields = ["HourlyWindGustSpeed", "HourlyPrecipitation", "HourlySeaLevelPressure",
              "HourlyWindSpeed", "HourlyVisibility"]
    forecasts = notebook_table("eda_weather_forecasts", "Forecast condition and hazard rates", "ifr")
    flags = ["ifr", "thunderstorm", "wind_shear", "freezing_precip"]
    charts = {
        "eda_noaa_blank_measurements.png": bar_chart(
            ["Wind gust", "Precipitation", "Sea-level pressure", "Wind speed", "Visibility"],
            [float(surface[field][-1]) for field in fields],
            "Blank fields in NOAA airport reports",
            "Share of routine and special reports  ·  Full archive",
        ),
        "eda_taf_forecast_conditions.png": bar_chart(
            ["Low ceiling or visibility (IFR)", "Thunderstorms", "Wind shear", "Freezing precipitation"],
            [float(forecasts[flag][-1]) for flag in flags],
            "Terminal forecast conditions",
            "Share of valid forecast segments  ·  Full study archive",
        ),
        "eda_sigmet_monthly_volume.png": sigmet_volume(),
    }
    for filename, fig in charts.items():
        fig.savefig(EDA_OUTPUT / filename, dpi=220, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
