"""
Live Solar forecast (challenge 4) = research solar 10a (pvlib physics per MaStR cell × learned gain + NN residual).

    ŷ_c = a0 · exp(s_θ(x_c)) · P_phys,c + cap_c · b_θ(x_c),   ŷ = Σ_c ŷ_c ≥ 0
    3 seeds, weight decay 0.01 (chosen on validation), trained on all days ≤ D−2 (backtest: ≤ window start − 2)

Steps: refresh the two weather archives (PV points + MaStR cells, Open-Meteo previous runs, day1 ≤ 14:00 / day2)
and ENTSO-E actuals → rebuild research/solar caches (features.pkl, 08 phys.pkl + cells.pkl) → train → predict.
Training takes ~30 s on MPS, so the nets are simply retrained on every run.
"""
from __future__ import annotations
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("WX_DAY1_LAST", "14")             # 18:00 deadline → default blend; price.py runs us with 6
from datetime import date
import numpy as np, pandas as pd
import arenalib as A

SOLAR = A.RESEARCH / "solar"
sys.path[:0] = [str(SOLAR), str(SOLAR / "08_pvphys")]
import common as C, pvphys                              # noqa: E402  (research/solar)
N10 = A.load_module("pvresid10", SOLAR / "10_pvresid" / "model.py")
N9 = N10.N9
WD = 0.01
TAG = f"solar{C.wf.wx_suffix()}"             # prepared-stamp name (wx6 for the price run)


def refresh_data(D: date):
    from shared import entsoe_data, weather_forecast as wf
    A.update_parquet(A.LONG / "solar_weather_dayahead.parquet", wf._download_solar, D)
    tab, _ = pvphys.cells(pvphys.units())
    pts = {c: (r.lat, r.lon, r.GW, r.region) for c, r in tab.iterrows()}
    A.update_parquet(A.LONG / "solar_mastr_grid_weather_dayahead.parquet",
                     lambda s, e: wf._download_points(pts, pvphys.VARS, s, e), D)
    if C.wf.DAY1_LAST_HOUR == 14 and A.downloads_enabled():   # actuals = training target; price (wx6) needs only physics
        try:
            entsoe_data.solar_entsoe(refresh=True)
        except Exception as exc:                        # ENTSO-E often overloaded: train on the cached days
            A.log(f"  WARNING solar actuals not refreshed ({str(exc)[:80]}); using cached data")
    C.build(refresh=True); pvphys.build(refresh=True)
    A.mark_prepared(TAG, D)


def predict(D: date, refresh: bool = True) -> np.ndarray:
    import torch
    if refresh and not A.is_prepared(TAG, D):
        refresh_data(D)
    F, X, cap, slots, day, ok = N9.inputs(hybrid=True)
    days = F["days"]; Dt = pd.Timestamp(D)
    if Dt not in days or not ok[days.get_loc(Dt)]:
        raise RuntimeError(f"solar inputs for {D} incomplete (weather archive / capacity)")
    i = days.get_loc(Dt); idx = np.where(C.train_mask(F, Dt, ok))[0]
    Y = F["Y"].values / 1e4
    Yd = np.nan_to_num(Y[:, slots]).astype(np.float32); M = (day[:, slots] & np.isfinite(Y[:, slots])).astype(np.float32)
    Xt, Ct = torch.as_tensor(X, device=N9.DEV), torch.as_tensor(np.nan_to_num(cap), device=N9.DEV)
    Yt, Mt = torch.as_tensor(Yd, device=N9.DEV), torch.as_tensor(M, device=N9.DEV)
    A.log(f"  solar 10a: {len(idx)} training days up to {days[idx[-1]].date()}, X {tuple(X.shape)} on {N9.DEV}")
    preds = []
    for seed in range(N9.SEEDS):
        net, ep = N9.train(Xt, Ct, Yt, Mt, idx, WD, seed)
        with torch.no_grad(): preds.append(net(Xt[[i]], Ct[[i]]).cpu().numpy()[0] * 1e4)
        A.log(f"    seed {seed}: {ep} epochs, a0 {N10.STATE['a0']:.3f}")
    full = np.zeros(96); full[slots] = np.mean(preds, 0)
    return np.clip(np.where(day[i], full, 0.0), 0, None)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":                         # data + caches only (used by price.py)
        refresh_data(date.fromisoformat(sys.argv[2]))
    else:
        A.cli(predict)
