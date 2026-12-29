"""
Forecast residual load (leakage-safe proxy for "negative-price risk"), day × 96 quarter-hours, MW:

    RL(D,t) = L̂(D,t) − g_s·P_solar,phys(D,t) − g_on·P_on,phys(D,t) − g_off·P_off,phys(D,t)

    L̂        source='tso': ENTSO-E TSO day-ahead load forecast (published ≤ 10:00 on D−1)
             source='own': our load model 16 Chronos base (shared/own_load.py, context ≤ D−2)
    P_phys   our deterministic physics engines on archived day-ahead weather forecasts
             (solar: 08_pvphys pvlib + MaStR; wind: windphys + MaStR turbines)
    g        one gain each, least squares against the actuals on days before 2025-12-13
             (= first validation block − 2 days), so nothing after that date informs the proxy.

Why: when solar + wind exceed demand, day-ahead prices turn negative and wind parks are switched off
(no market premium at negative prices). diag_curtailment.py: onshore output drops to ~50 % of physics at
prices < −50 €/MWh, offshore to ~25 %.
"""
import pickle, sys
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import numpy as np, pandas as pd
import common as C, windphys as W
from shared import data, entsoe_data, smard_gen

FIT_END = pd.Timestamp("2025-12-13")
_CACHE = {}


def _daily(s):
    M = data.to_daily_matrix(s); M.index = pd.DatetimeIndex(pd.to_datetime(M.index)); return M


def _gain(P, Y, days):
    m = (days < FIT_END)[:, None] & np.isfinite(P) & np.isfinite(Y)
    return float((P[m] * Y[m]).sum() / (P[m] ** 2).sum())


def build(days: pd.DatetimeIndex, source: str = "tso") -> dict:
    if ("rl", source) in _CACHE:
        return {k: v.reindex(days) for k, v in _CACHE[("rl", source)].items()}
    if source == "own":
        from shared import own_load
        L = own_load.daily(days)
    else:
        s = pd.read_csv(C.MODELS.parent / "data" / "long" / "load_forecast_entsoe.csv", index_col=0).iloc[:, 0]
        s.index = pd.to_datetime(s.index, utc=True)    # cached file directly (load_forecast() would try a 2018 backfill)
        L = _daily(s).reindex(days)
    S = pickle.loads((HERE.parent / "solar" / "08_pvphys" / "cache" / f"phys{W.wf.wx_suffix()}.pkl").read_bytes())["M"]["P"].reindex(days)
    Ys = _daily(smard_gen.series("solar", refresh=False)).reindex(days)
    gs = _gain(S.values, Ys.values, days); parts = {"solar": gs * S}
    gains = {"solar": gs}
    for k in ["onshore", "offshore"]:
        Pk = W.build(k)["P"]; Fk = C.build(k); Pk = Pk.reindex(days); Yk = Fk["Y"].reindex(days)
        gains[k] = _gain(Pk.values, Yk.values, days); parts[k] = gains[k] * Pk
    RL = L - parts["solar"] - parts["onshore"] - parts["offshore"]
    out = {"load": L, "solar": parts["solar"], "wind": parts["onshore"] + parts["offshore"], "rl": RL}
    _CACHE[("rl", source)] = out; _CACHE["gains"] = gains
    return out


if __name__ == "__main__":
    F = C.build("onshore"); R = build(F["days"]); print("gains", {k: round(v, 3) for k, v in _CACHE["gains"].items()})
    from diag_curtailment import prices
    pr = _daily(prices().tz_convert(C.TZ)).reindex(F["days"]).values; rl = R["rl"].values
    ok = np.isfinite(pr) & np.isfinite(rl)
    print(f"corr(RL forecast, DA price) = {np.corrcoef(rl[ok], pr[ok])[0, 1]:.3f}")
    b = pd.cut(rl[ok] / 1000, [-100, 0, 10, 20, 30, 40, 100])
    print(pd.DataFrame({"b": b, "neg": pr[ok] < 0}).groupby("b", observed=True).neg.agg(["mean", "size"]).round(3).to_string())
