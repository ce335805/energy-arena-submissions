"""Plots for backtest results (palette: validated categorical slots 1–2)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID, SHADE = "#191919", "#666666", "#e6e6e6", "#f3f3f3"
TZ = "Europe/Berlin"


def style(ax, kfmt: bool = True) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    if kfmt:
        ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k")


def plot_backtest(res: pd.DataFrame, daily: pd.DataFrame, summary: dict, path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), gridspec_kw={"height_ratios": [1.4, 1]})

    ts = pd.to_datetime(res.ts)
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize("UTC")
    ts = ts.dt.tz_convert(TZ)
    for day in pd.to_datetime(sorted(res.day.unique())):
        if day.weekday() >= 5:
            d0 = day.tz_localize(TZ)
            ax1.axvspan(d0, d0 + pd.Timedelta(days=1), color=SHADE, linewidth=0)
    ax1.plot(ts, res.actual, color=BLUE, linewidth=1.4, label="actual")
    ax1.plot(ts, res.forecast, color=ORANGE, linewidth=1.4, label="forecast")
    ax1.legend(loc="upper left", frameon=False, fontsize=10, labelcolor=TEXT, ncol=2)
    ax1.set_title(
        f"{summary['model']} · walk-forward backtest {summary['test_days']} · "
        f"RMSE {summary['rmse_pooled']:,.0f} MW · bias {summary['bias']:+,.0f} MW  (grey = weekend)",
        loc="left", color=TEXT, fontsize=11.5)
    ax1.set_ylabel("MW", color=TEXT2)
    ax1.xaxis.set_major_locator(mdates.DayLocator(interval=7, tz=TZ))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b", tz=TZ))
    style(ax1)

    x = range(len(daily))
    ax2.bar(x, daily.rmse, color=ORANGE, width=0.7)
    ax2.axhline(summary["rmse_pooled"], color=TEXT2, linewidth=1, linestyle="--")
    ax2.text(len(daily) - 0.4, summary["rmse_pooled"], f" pooled {summary['rmse_pooled']:,.0f}",
             va="bottom", ha="right", color=TEXT, fontsize=9)
    ax2.set_xticks(list(x))
    ax2.set_xticklabels([f"{d:%a}\n{d:%d.%m}" for d in daily.index], fontsize=7.5)
    ax2.set_title("RMSE per test day (MW)", loc="left", color=TEXT, fontsize=11.5)
    ax2.set_xlim(-0.6, len(daily) - 0.4)
    style(ax2)

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
