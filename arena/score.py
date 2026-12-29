"""
Score saved payloads (dry runs or real submissions) against the actuals, next to the backtest numbers.

    cd arena && ../energy-arena-participate/.venv/bin/python score.py            (uses cached actuals)
    ../energy-arena-participate/.venv/bin/python score.py --refresh              (fetch fresh actuals first)

Truth per target (as in research): load, solar, price = ENTSO-E; wind onshore / offshore = SMARD.
Output: scores/scores.csv (one row per payload) + a summary per target.
"""
from __future__ import annotations
import argparse, json, sys
from datetime import date
from pathlib import Path
import numpy as np, pandas as pd

ARENA = Path(__file__).resolve().parent
sys.path.insert(0, str(ARENA))
import arenalib as A                                    # noqa: E402
from shared import data                                 # noqa: E402

TRUTH = {"load": "load_entsoe.csv", "solar": "solar_entsoe.csv", "wind_onshore": "smard_wind_onshore.csv",
         "wind_offshore": "smard_wind_offshore.csv", "price": "da_price_entsoe.csv"}
BACKTEST = {"load": ("research/load/16_chronos_adaptive/seeds", None),        # (path, key) only for the README table
            "solar": "research/solar/10_pvresid/residual/summary.json",
            "wind_onshore": "research/wind/onshore/09_phys_resid_rl/summary.json",
            "wind_offshore": "research/wind/offshore/09_phys_resid_rl/summary.json",
            "price": "research/price/05_chronos_mlp/summary.json"}


def backtest(name):
    p = BACKTEST[name]
    if isinstance(p, tuple):
        return {"val_long": 1660.0, "test": 1452.0}                            # docs/learning/03_load_winner.md (10 seeds)
    s = json.loads((A.ROOT / p).read_text()); return {"val_long": s["val_long"], "test": s["test"]}


def refresh():
    from shared import entsoe_data, smard_gen
    c = entsoe_data._client()
    A.update_series(A.LONG / "load_entsoe.csv", lambda a, b: c.query_load("DE_LU", start=a, end=b))
    A.update_series(A.LONG / "da_price_entsoe.csv", lambda a, b: c.query_day_ahead_prices("DE_LU", start=a, end=b))
    entsoe_data.solar_entsoe(refresh=True)
    for k in ("onshore", "offshore"):
        A.update_series(A.LONG / f"smard_wind_{k}.csv",
                        lambda a, b, k=k: smard_gen._download(smard_gen.MODULES[f"wind_{k}"], a, b))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--refresh", action="store_true"); a = ap.parse_args()
    if a.refresh: refresh()
    truth = {}
    rows = []
    for f in sorted((ARENA / "payloads").glob("*/c*.json")):
        D = date.fromisoformat(f.parent.name); name = f.stem.split("_", 1)[1]
        if name not in truth:
            M = data.to_daily_matrix(A.read_series(A.LONG / TRUTH[name])); M.index = pd.to_datetime(M.index); truth[name] = M
        M = truth[name]
        y = M.loc[pd.Timestamp(D)].values if pd.Timestamp(D) in M.index else np.full(96, np.nan)
        p = np.array(json.loads(f.read_text())["values"], float)
        if not np.isfinite(y).all():
            rows.append({"day": D, "target": name, "status": "no actuals yet"}); continue
        e = p - y
        rows.append({"day": D, "target": name, "status": "scored", "rmse": np.sqrt(np.mean(e ** 2)),
                     "mae": np.abs(e).mean(), "bias": e.mean(), "mean_actual": y.mean(), "mean_forecast": p.mean()})
    if not rows:
        print("no payloads yet"); return
    R = pd.DataFrame(rows); (ARENA / "scores").mkdir(exist_ok=True); R.to_csv(ARENA / "scores" / "scores.csv", index=False)
    print(R.round(1).to_string(index=False))
    S = R[R.status == "scored"]
    if len(S):
        print("\nlive vs backtest (RMSE):")
        for name, g in S.groupby("target"):
            b = backtest(name); live = np.sqrt(np.mean(g.rmse ** 2))
            print(f"  {name:14s} live {live:9.1f} over {len(g):2d} day(s)   backtest val_long {b['val_long']:9.1f}  test {b['test']:9.1f}")


if __name__ == "__main__":
    main()
