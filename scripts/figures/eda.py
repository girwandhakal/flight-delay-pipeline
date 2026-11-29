"""Generate two slide charts for the configured BTS study window."""

import pandas as pd

from scripts.common.config import read_config
from scripts.figures.presentation import ACCENT, EDA_OUTPUT, INK, MUTED, ROOT, PercentFormatter, plt


def summarize_flights():
    settings = read_config(ROOT / "config.json")["datasets"]["bts"]
    months = pd.period_range(settings["start_month"], settings["end_month"], freq="M")
    monthly = []
    by_hour = []
    for month in months:
        folder = ROOT / settings["output_directory"] / f"{month.year:04}" / f"{month.month:02}"
        path, = folder.glob("On_Time_Reporting_Carrier_On_Time_Performance_*.csv")
        flights = pd.read_csv(path, usecols=["Cancelled", "Diverted", "ArrDel15", "CRSDepTime"])
        # Match the notebook's completed-flight cohort and scheduled hour calculation.
        eligible = flights["Cancelled"].eq(0) & flights["Diverted"].eq(0) & flights["ArrDel15"].isin([0, 1])
        flights = flights.loc[eligible]
        delayed = flights["ArrDel15"]
        hour = (pd.to_numeric(flights["CRSDepTime"], errors="coerce") // 100) % 24
        monthly.append((len(flights), delayed.sum()))
        by_hour.append(delayed.groupby(hour).agg(["size", "sum"]))
    monthly = pd.DataFrame(monthly, index=months, columns=["size", "sum"])
    hourly = pd.concat(by_hour).groupby(level=0).sum()
    return monthly, hourly


def plot_rates(labels, rates, title, xlabel, filename, ticks=None):
    fig, ax = plt.subplots(figsize=(9.6, 4.7), layout="constrained")
    ax.plot(labels, rates, color=ACCENT, linewidth=2.8, marker="o", markersize=5)
    for value, offset in ((rates.idxmin(), -20), (rates.idxmax(), 10)):
        index = rates.index.get_loc(value)
        ax.annotate(f"{rates.iloc[index]:.1f}%", (labels[index], rates.iloc[index]),
                    xytext=(0, offset), textcoords="offset points", ha="center",
                    fontsize=14, fontweight="bold", color=INK)
    ax.set_ylim(0, rates.max() + 6)
    if ticks is not None:
        ax.set_xticks(ticks)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_title(title, loc="left", fontsize=22, fontweight="bold", color=INK, pad=13)
    ax.set_ylabel("Flights arriving 15+ min late", fontsize=13, color=MUTED, labelpad=8)
    ax.set_xlabel(xlabel, fontsize=13, color=MUTED, labelpad=9)
    ax.tick_params(axis="both", length=0, labelsize=12, colors=MUTED, pad=6)
    ax.grid(axis="y", color="#d8e2e9")
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
    fig.savefig(EDA_OUTPUT / filename, dpi=220, facecolor="white")
    plt.close(fig)


def main():
    monthly, hourly = summarize_flights()
    assert monthly["size"].sum() == hourly["size"].sum()
    assert monthly["sum"].sum() == hourly["sum"].sum()
    EDA_OUTPUT.mkdir(parents=True, exist_ok=True)
    plot_rates(monthly.index.strftime("%b ’%y"), 100 * monthly["sum"] / monthly["size"],
               "Arrival delay rate by month", "Flight month", "slide03_monthly_delay_rates.png",
               ticks=list(range(0, len(monthly), max(1, (len(monthly) - 1) // 6))))
    # The main operating day keeps sparse overnight groups from dominating the slide.
    daytime = hourly.loc[5:23]
    period = "–".join(month.strftime("%b %Y") for month in (monthly.index[0], monthly.index[-1]))
    plot_rates(daytime.index.to_list(), 100 * daytime["sum"] / daytime["size"],
               "Arrival delay rate by departure hour",
               f"Local scheduled departure hour  ·  {period}",
               "slide03_hourly_delay_rates.png", ticks=list(range(5, 24, 2)))
    print(f"{monthly['size'].sum():,} labeled completed flights, {monthly['sum'].sum():,.0f} delayed")


if __name__ == "__main__":
    main()
