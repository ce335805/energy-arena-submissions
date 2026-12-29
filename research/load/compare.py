"""
Compare all models that have been backtested (every research/NN_*/backtest_summary.csv).

    ../../../energy-arena-participate/.venv/bin/python compare.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from shared.plotting import TEXT, TEXT2, style  # noqa: E402

HERE = Path(__file__).parent
# fixed categorical order: color follows the model folder, never its rank
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def main() -> None:
    folders = sorted(p.parent for p in HERE.glob("[0-9][0-9]_*/backtest_summary.csv"))
    summary = pd.concat([pd.read_csv(f / "backtest_summary.csv") for f in folders], ignore_index=True)
    daily = {f.name: pd.read_csv(f / "backtest_daily.csv") for f in folders}
    colors = {f.name: PALETTE[i % len(PALETTE)] for i, f in enumerate(folders)}

    print(summary[["model", "rmse_pooled", "rmse_last7", "mae", "bias"]].round(0).to_string(index=False))
    summary.to_csv(HERE / "comparison.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1, 1.6]})

    # Panel 1: pooled RMSE per model (one color per model, labelled directly)
    x = np.arange(len(folders))
    for i, f in enumerate(folders):
        v = summary.rmse_pooled.iloc[i]
        ax1.bar(i, v, color=colors[f.name], width=0.6)
        ax1.text(i, v, f"{v:,.0f}", ha="center", va="bottom", color=TEXT, fontsize=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels([m.split(" (")[0] for m in summary.model], fontsize=9)
    ax1.set_title(f"Pooled RMSE (MW), {summary.test_days.iloc[0]}", loc="left", color=TEXT, fontsize=11)
    style(ax1, kfmt=False)

    # Panel 2: RMSE by weekday of the target day
    n = len(folders)
    w = 0.8 / n
    for i, f in enumerate(folders):
        by_wd = daily[f.name].groupby("weekday").rmse.mean().reindex(WEEKDAYS)
        ax2.bar(np.arange(7) + (i - (n - 1) / 2) * w, by_wd.values, width=w * 0.92,
                color=colors[f.name], label=summary.model.iloc[i])
    ax2.set_xticks(range(7))
    ax2.set_xticklabels(WEEKDAYS)
    ax2.set_title("Mean daily RMSE by weekday of the target day (MW)", loc="left", color=TEXT, fontsize=11)
    ax2.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="upper right")
    ax2.set_ylabel("MW", color=TEXT2)
    style(ax2, kfmt=False)

    fig.tight_layout()
    fig.savefig(HERE / "comparison.png", dpi=120)
    print(f"\nsaved {HERE / 'comparison.png'}")


if __name__ == "__main__":
    main()
