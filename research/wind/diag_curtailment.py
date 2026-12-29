"""
Diagnostic: is wind curtailed when solar floods the grid / prices turn negative?

Mechanisms: (1) market: since the EEG 2023 / "Solarspitzengesetz" (Feb 2025) plants get no market premium in hours
with negative day-ahead prices, so direct marketers switch wind off when price < 0 (older plants: when price <
−premium). (2) grid: redispatch (congestion north → south), mainly in strong wind, sometimes together with solar.

Test: the physics engine (windphys) knows nothing about prices or solar. If the hypothesis holds, the ratio
    r = actual / (a0 · P_phys)
drops in quarter-hours with negative prices / high solar, at the same forecast wind. We also check whether the
best existing models (07 ensemble, 09) still make a systematic error in those hours (= exploitable).
Prices: ENTSO-E day-ahead DE_LU (cached data/long/da_price_entsoe.csv). → <kind>/09_phys_resid/curtailment.png
"""
import os, sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, "."); sys.path.insert(0, "..")
import common as C, windphys as W
from shared import data, smard_gen

ROOT = Path(__file__).resolve().parents[2]; PC = ROOT / "data" / "long" / "da_price_entsoe.csv"


def prices() -> pd.Series:
    if PC.exists():
        s = pd.read_csv(PC, index_col=0, parse_dates=True).iloc[:, 0]; s.index = pd.to_datetime(s.index, utc=True); return s
    from dotenv import load_dotenv; from entsoe import EntsoePandasClient
    load_dotenv(ROOT / "energy-arena-participate" / ".env"); c = EntsoePandasClient(api_key=os.environ["ENTSOE_API_KEY"])
    parts, s = [], pd.Timestamp("2024-02-25", tz="Europe/Berlin")
    while s < pd.Timestamp.now(tz="Europe/Berlin"):
        e = min(s + pd.Timedelta(days=90), pd.Timestamp.now(tz="Europe/Berlin").normalize() + pd.Timedelta(days=1))
        parts.append(c.query_day_ahead_prices("DE_LU", start=s, end=e)); s = e
    p = pd.concat(parts); p = p[~p.index.duplicated()].tz_convert("UTC")
    p = p.resample("15min").ffill()                       # hourly prices (until Oct 2025) → quarter-hours
    p.to_frame("eur_mwh").to_csv(PC); return p


def main():
    pr = data.to_daily_matrix(prices().tz_convert(C.TZ)); pr.index = pd.DatetimeIndex(pd.to_datetime(pr.index))
    sol = data.to_daily_matrix(smard_gen.series("solar", refresh=False)); sol.index = pd.DatetimeIndex(pd.to_datetime(sol.index))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for row, kind in enumerate(["onshore", "offshore"]):
        F = C.build(kind); D = W.build(kind); days = F["days"]
        y, P = F["Y"].values, D["P"].reindex(days).values; cap = D["cap"].reindex(days).values[:, None]
        p, s = pr.reindex(days).values, sol.reindex(days).values
        ok = np.isfinite(y) & np.isfinite(P) & np.isfinite(p) & np.isfinite(s) & (P / cap > .15)   # enough wind
        a0 = (P[ok] * y[ok]).sum() / (P[ok] ** 2).sum(); r = y / (a0 * P)
        print(f"\n{kind}: a0 {a0:.3f}, quarter-hours used {ok.sum():,}, negative-price share {np.mean(p[ok] < 0):.1%}")
        # (a) by price bin
        pb = pd.cut(p[ok], [-1e4, -50, -5, 0, 20, 60, 1e4], labels=["<−50", "−50…−5", "−5…0", "0…20", "20…60", ">60"])
        t = pd.DataFrame({"pb": pb, "r": r[ok]}).groupby("pb", observed=True).r.agg(["mean", "size"])
        print("ratio actual/physics by day-ahead price (€/MWh):\n", t.round(3).to_string())
        ax = axes[row, 0]; ax.bar(t.index.astype(str), t["mean"], color="#257de0"); ax.axhline(1, color="#666", lw=.8)
        ax.set_title(f"{kind}: actual / physics by DA price", loc="left", fontsize=10); ax.set_ylim(0, 1.3)
        # (b) by solar share at same time, daytime only
        day = np.broadcast_to(np.arange(96) // 4, y.shape); dt = ok & (day >= 9) & (day <= 15)
        sb = pd.cut(s[dt] / 1000, [0, 10, 20, 30, 40, 50, 100], labels=["<10", "10–20", "20–30", "30–40", "40–50", ">50"])
        t2 = pd.DataFrame({"sb": sb, "r": r[dt], "neg": p[dt] < 0}).groupby("sb", observed=True).agg(r=("r", "mean"), neg=("neg", "mean"), n=("r", "size"))
        print("ratio by solar generation GW (9–16 h):\n", t2.round(3).to_string())
        ax = axes[row, 1]; ax.bar(t2.index.astype(str), t2.r, color="#f2b134", label="actual/physics")
        ax.plot(t2.index.astype(str), t2.neg, "o-", color="#d1495b", label="share price < 0"); ax.axhline(1, color="#666", lw=.8)
        ax.set_title(f"{kind}: by solar GW, 9–16 h", loc="left", fontsize=10); ax.set_ylim(0, 1.3); ax.legend(frameon=False, fontsize=8)
        # (c) residual of our best models in val/test, price < 0 vs ≥ 0
        res = {}
        for m in ["07_ensemble", "09_phys_resid", "01_ridge"]:
            R = pd.read_csv(C.WIND / kind / m / "forecasts.csv"); R["day"] = pd.to_datetime(R.day)
            R["price"] = pr.stack().reindex(pd.MultiIndex.from_arrays([R.day, R.slot])).values
            R["e"] = R.forecast - R.actual; g = R.dropna(subset=["price"]).groupby(R.price < 0).e
            res[m] = {"bias p<0": g.mean().get(True, np.nan), "bias p≥0": g.mean().get(False, np.nan),
                      "rmse p<0": np.sqrt((R.e[R.price < 0] ** 2).mean()), "n p<0": int((R.price < 0).sum()),
                      "share of SSE from p<0": float((R.e[R.price < 0] ** 2).sum() / (R.e ** 2).sum())}
        T = pd.DataFrame(res).T; print("val+test errors of existing models (MW):\n", T.round(3).to_string())
        ax = axes[row, 2]; ax.bar(T.index, T["bias p<0"], color="#d1495b", label="bias when price < 0")
        ax.bar(T.index, T["bias p≥0"], color="#257de0", alpha=.6, label="bias when price ≥ 0"); ax.axhline(0, color="#666", lw=.8)
        ax.set_title(f"{kind}: forecast − actual (val+test), MW", loc="left", fontsize=10); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(C.WIND / "curtailment.png", dpi=110); print("\n→ wind/curtailment.png")


if __name__ == "__main__":
    main()
