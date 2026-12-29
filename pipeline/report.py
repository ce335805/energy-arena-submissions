"""Daily review report for target day D → gold/runs/<D>/report.md + report.png.

Plot per challenge: our forecast for D, yesterday's actual (D−1, on D's clock) and ± backtest test RMSE as a band;
the TSO forecast is drawn for visual comparison only (never a model input). Below: per-challenge status, QA findings,
rolling live RMSE (7 / 30 days) vs backtest RMSE. Written even when QA blocked (that is when you need it most).

    python -m pipeline.report --date D [--run RUN_ID]
"""
from __future__ import annotations
import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import challenges, forecast_store, manifest
from .lake import asof, paths

ROOT = paths.ROOT
BACKTEST = {  # challenge → research summary.json of the live model (load: model 16, 10-seed backtest, no summary)
    "20": {"val_long": 1660.0, "test": 1452.0},
    "4": "research/solar/10_pvresid/residual/summary.json",
    "6": "research/wind/onshore/09_phys_resid_rlown/summary.json",
    "64": "research/wind/offshore/09_phys_resid_rlown/summary.json",
    "2": "research/price/05_chronos_mlp_ownload/summary.json",
}
TSO = {"load": "load.forecast.tso", "solar": "solar.forecast.tso", "wind_onshore": "wind_onshore.forecast.tso",
       "wind_offshore": "wind_offshore.forecast.tso"}


def backtest(cid: str) -> dict:
    b = BACKTEST.get(cid)
    if isinstance(b, dict) or b is None:
        return b or {}
    p = ROOT / b
    if not p.exists():
        return {}
    s = json.loads(p.read_text())
    return {k: s[k] for k in ("val_long", "test") if k in s}


def _series(sid: str, D: date, purpose: str = "model") -> np.ndarray | None:
    t = challenges.slots(D)
    try:
        v = asof.series(sid, t[0], t[-1] + pd.Timedelta("15min"), purpose=purpose).reindex(t).to_numpy(dtype=float)
    except Exception:
        return None
    return v if np.isfinite(v).any() else None


def live_rmse(cid: str, D: date, days: int) -> tuple[float, int]:
    """sqrt(mean RMSE²) over the last `days` target days before D; submitted run preferred, else the latest live run."""
    from .steps.score import read
    s = read()
    s = s[(s.challenge_id == cid) & (s.D < D.isoformat()) & (s.D >= (D - timedelta(days=days)).isoformat())]
    if "hindcast" in s:
        s = s[~s.hindcast.astype(bool)]                    # hindcasts saw data from after the deadline
    if s.empty:
        return float("nan"), 0
    s = s.sort_values(["submitted", "run_id"]).groupby("D").tail(1)
    return float(np.sqrt(np.mean(s.rmse ** 2))), len(s)


def _plot(D: date, run: manifest.Run, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cids = list(run.challenges)
    fig, axes = plt.subplots(len(cids), 1, figsize=(10, 2.6 * max(len(cids), 1)), squeeze=False)
    for ax, cid in zip(axes[:, 0], cids):
        c = challenges.get(cid)
        st = run.challenges[cid].get("status")
        ax.set_title(f"{cid} {c['target']}  [{st}]", loc="left", fontsize=10)
        ax.set_ylabel(c["unit"])
        h = np.arange(len(challenges.slots(D))) / 4
        try:
            f = forecast_store.load_forecast(D, cid, run.run_id).to_numpy()
        except LookupError:
            f = None
        yest = _series(c["truth"], D - timedelta(days=1))
        if yest is not None:
            ax.plot(np.arange(len(yest)) / 4, yest, color="0.55", lw=1, label="actual D−1")
        tso = _series(TSO[c["target"]], D, purpose="benchmark") if c["target"] in TSO else None
        if tso is not None:
            ax.plot(np.arange(len(tso)) / 4, tso, color="tab:orange", lw=1, ls="--", label="TSO (comparison only)")
        if f is not None:
            r = backtest(cid).get("test")
            if r:
                ax.fill_between(h, f - r, f + r, color="tab:blue", alpha=0.15, lw=0, label=f"± backtest RMSE {r:,.0f}")
            ax.plot(h, f, color="tab:blue", lw=1.6, label="forecast D")
        else:
            ax.text(0.5, 0.5, "no forecast stored", transform=ax.transAxes, ha="center", va="center", color="0.4")
        ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 3)); ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper left", frameon=False)
    axes[-1, 0].set_xlabel(f"hour of {D} (Europe/Berlin)")
    fig.tight_layout()
    tmp = path.with_name(path.stem + ".tmp.png")
    fig.savefig(tmp, dpi=110)
    plt.close(fig)
    tmp.replace(path)


def daily(D: date, run: manifest.Run | None = None) -> Path:
    if run is None:
        runs = manifest.runs_for(D)
        if not runs:
            raise LookupError(f"no run for {D}")
        run = runs[-1]
    out = paths.gold() / "runs" / D.isoformat()
    out.mkdir(parents=True, exist_ok=True)
    md, png = out / "report.md", out / "report.png"
    _plot(D, run, png)
    L = [f"# Daily report — target day {D}", "",
         f"run `{run.run_id}` · status **{run.status}** · commit `{run.git_commit}`", "", f"![forecasts]({png.name})", "",
         "## Challenges", "", "| id | target | status | model | live RMSE 7d (n) | live RMSE 30d (n) | backtest val / test |",
         "|---|---|---|---|---|---|---|"]
    for cid, info in run.challenges.items():
        c = challenges.get(cid)
        r7, n7 = live_rmse(cid, D, 7)
        r30, n30 = live_rmse(cid, D, 30)
        b = backtest(cid)
        fmt = lambda x: "–" if x is None or not np.isfinite(x) else f"{x:,.1f}"
        L.append(f"| {cid} | {c['target']} | {info.get('status')} | {info.get('model_id', '')} | {fmt(r7)} ({n7}) | "
                 f"{fmt(r30)} ({n30}) | {fmt(b.get('val_long'))} / {fmt(b.get('test'))} |")
    L += ["", "## QA findings", ""]
    if run.findings:
        L += ["| level | id | rule | detail |", "|---|---|---|---|"]
        L += [f"| {f.get('level')} | {f.get('challenge_id')} | {f.get('rule')} | {f.get('detail')} |" for f in run.findings]
    else:
        L.append("none")
    L += ["", "## Steps", "", "| step | status | detail |", "|---|---|---|"]
    L += [f"| {s.name} | {s.status} | {json.dumps(s.detail, default=str)[:200]} |" for s in run.steps]
    tmp = md.with_name(md.name + ".tmp")
    tmp.write_text("\n".join(L) + "\n")
    tmp.replace(md)
    return md


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="daily review report")
    ap.add_argument("--date", required=True)
    ap.add_argument("--run")
    a = ap.parse_args(argv)
    D = date.fromisoformat(a.date)
    run = next((r for r in manifest.runs_for(D) if r.run_id == a.run), None) if a.run else None
    print(daily(D, run))


if __name__ == "__main__":
    main()
