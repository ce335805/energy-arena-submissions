"""
Explore inputs and outputs for challenge 20 (Total Load, DE_LU, point forecast).

- INPUT:  past quarter-hourly load from SMARD (a pandas Series: UTC timestamp -> MW)
- OUTPUT: 96 quarter-hourly values (MW) for the target day, as the Arena expects

Run from anywhere (uses the repo's venv):
    ../../../energy-arena-participate/.venv/bin/python explore_load.py
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

# Make the starter repo importable without putting our code inside it.
REPO = Path(__file__).resolve().parents[3] / "energy-arena-participate"
sys.path.insert(0, str(REPO))

from _starter_core import _load_local_env_values, _resolve_challenge_context  # noqa: E402
from data_loaders import load_smard_series  # noqa: E402
from starter_model import build_starter_payload  # noqa: E402

CHALLENGE_ID = "20"
TARGET_DAY = date(2026, 12, 12)  # Saturday, next target start
HISTORY_DAYS = 28
OUT = Path(__file__).resolve().parent
TZ = "Europe/Berlin"

BLUE, ORANGE = "#257de0", "#f47230"  # validated categorical slots 1 + 2
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def main() -> None:
    env = _load_local_env_values()
    ctx = _resolve_challenge_context(
        api_base=env.get("ARENA_API_BASE_URL", "https://api.energy-arena.org"),
        challenge_id=CHALLENGE_ID,
        area=None,
        arena_api_key=env.get("ARENA_API_KEY"),
    )

    # ---------- INPUT: history, one SMARD request per day ----------
    parts = []
    for i in range(HISTORY_DAYS, 0, -1):
        day = TARGET_DAY - timedelta(days=i)
        s = load_smard_series(challenge_context=ctx, delivery_date=day)
        print(f"  {day} ({day:%a}): {len(s):3d} values")
        parts.append(s)
    history = pd.concat(parts).sort_index()
    history = history[~history.index.duplicated()]
    history.to_csv(OUT / "history_load_de_lu.csv", header=["load_mw"])

    print("\nINPUT (history) -------------------------------")
    print(f"type: {type(history).__name__}, length: {len(history)}, dtype: {history.dtype}")
    print(history.head(4).to_string())
    print("...")
    print(history.tail(4).to_string())
    print(f"min {history.min():,.0f} MW | mean {history.mean():,.0f} MW | max {history.max():,.0f} MW")

    # ---------- OUTPUT: what the baseline produces for the target day ----------
    payload = build_starter_payload(
        target_date=TARGET_DAY, challenge_context=ctx, data_source="smard", entsoe_api_key=""
    )
    values = payload["values"]
    target_index = pd.date_range(
        pd.Timestamp(TARGET_DAY, tz=TZ), periods=len(values), freq="15min"
    )
    forecast = pd.Series(values, index=target_index)

    print("\nOUTPUT (payload) ------------------------------")
    print({k: v for k, v in payload.items() if k != "values"})
    print(f"values: list of {len(values)} floats, first 4: {values[:4]}")

    plot(history.tz_convert(TZ), forecast)


def style(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k")


def plot(history: pd.Series, forecast: pd.Series) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8.5), gridspec_kw={"height_ratios": [1.2, 1]})
    fig.patch.set_facecolor("white")

    # --- Panel 1: the whole picture: 4 weeks in, 1 day out
    for day in pd.date_range(history.index[0].normalize(), forecast.index[-1], freq="D"):
        if day.weekday() >= 5:  # shade weekends
            ax1.axvspan(day, day + pd.Timedelta(days=1), color="#f3f3f3", linewidth=0)
    ax1.plot(history.index, history.values, color=BLUE, linewidth=1.2)
    ax1.plot(forecast.index, forecast.values, color=ORANGE, linewidth=2)
    ax1.text(history.index[len(history) // 2], history.max() * 1.01, "Input: actual load (SMARD)",
             color=TEXT, fontsize=10, ha="center")
    ax1.annotate("Output: baseline\nforecast (Sat)", xy=(forecast.index[48], forecast.iloc[48]),
                 xytext=(-130, 30), textcoords="offset points", color=TEXT, fontsize=10,
                 arrowprops={"arrowstyle": "-", "color": TEXT2, "linewidth": 0.8})
    ax1.set_title("Challenge 20 · Total Load DE_LU · 4 weeks of input → 1 day of output (grey = weekend)",
                  loc="left", color=TEXT, fontsize=12)
    ax1.set_ylabel("MW", color=TEXT2)
    ax1.xaxis.set_major_locator(mdates.DayLocator(interval=7, tz=TZ))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b", tz=TZ))
    style(ax1)

    # --- Panel 2: why "copy D-2" is risky on a Saturday: overlay by time of day
    hours = [i / 4 for i in range(len(forecast))]
    source_day = forecast.index[0] - pd.Timedelta(days=2)
    last_sat = forecast.index[0] - pd.Timedelta(days=7)
    sat = history[last_sat: last_sat + pd.Timedelta(hours=23, minutes=45)]
    ax2.plot(hours[: len(sat)], sat.values, color=BLUE, linewidth=2)
    ax2.plot(hours, forecast.values, color=ORANGE, linewidth=2)
    ax2.text(hours[60], sat.iloc[60] - 3500, f"Last Saturday ({last_sat:%d %b}), actual",
             color=TEXT, fontsize=10)
    ax2.text(hours[60], forecast.iloc[60] + 1500,
             f"Baseline for Sat {forecast.index[0]:%d %b} = copy of Thu {source_day:%d %b}",
             color=TEXT, fontsize=10)
    gap = (forecast.values[: len(sat)] - sat.values).mean()
    ax2.set_title(f"Same 24 hours side by side: copying a Thursday into a Saturday "
                  f"overshoots by ~{gap:,.0f} MW on average", loc="left", color=TEXT, fontsize=12)
    ax2.set_xlabel("Hour of day (local time)", color=TEXT2)
    ax2.set_ylabel("MW", color=TEXT2)
    ax2.set_xticks(range(0, 25, 3))
    ax2.set_xlim(0, 24)
    style(ax2)

    fig.tight_layout()
    path = OUT / "load_inputs_outputs.png"
    fig.savefig(path, dpi=130)
    print(f"\nPlot saved: {path}")


if __name__ == "__main__":
    main()
