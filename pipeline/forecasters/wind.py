"""
Live Wind forecasts (challenge 6 onshore, 64 offshore) = research wind 09_phys_resid_rlown.

    ŷ = Σ_c [ a0 · exp(s_θ(x_c)) · P_phys,c + cap_c · b_θ(x_c) ]     (MaStR turbines → hub-height power curves)
    x_c also holds forecast load, solar and residual load (rload.py) → curtailment / negative-price hours;
    load = OUR load forecast (load model 16 base), no TSO forecast is used
    3 seeds, weight decay as chosen on validation (summary.json), trained on all days ≤ D−2

Steps: refresh both wind weather archives, SMARD wind actuals (the wind target), own load forecast for D →
rebuild research/wind caches for BOTH kinds (rload needs both) → train → predict.
Needs fresh solar caches (features.pkl ghi, 08 phys.pkl for rload) → run solar.py first (pipeline.daily does: solar before wind).
"""
from __future__ import annotations
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("WX_DAY1_LAST", "14")
from datetime import date
import numpy as np, pandas as pd
import arenalib as A

WIND = A.RESEARCH / "wind"
sys.path[:0] = [str(WIND)]
import common as C, windphys as W                       # noqa: E402  (research/wind)
m09 = A.load_module("m09_phys_resid", WIND / "methods" / "m09_phys_resid.py")
METHOD = "09_phys_resid_rlown"
WD = {k: float(__import__("json").loads((WIND / k / METHOD / "summary.json").read_text())["chosen"].split("=")[1])
      for k in ("onshore", "offshore")}
TAG = f"wind{C.wf.wx_suffix()}"


def refresh_data(D: date):
    from shared import smard_gen, weather_forecast as wf
    if not A.is_prepared(f"solar{C.wf.wx_suffix()}", D):          # wind features use solar ghi + rload solar P
        import subprocess
        A.log("  solar caches not fresh → solar.py prepare first")
        if subprocess.run([sys.executable, str(Path(__file__).with_name("solar.py")), "prepare", D.isoformat()]).returncode:
            raise RuntimeError("solar prepare failed")
    for k in ("onshore", "offshore"):
        A.update_parquet(A.LONG / f"wind_{k}_weather_dayahead.parquet",
                         lambda s, e, k=k: wf._download_points(wf.WIND_POINTS[k], wf.WIND_VARS, s, e), D)
        A.update_series(A.LONG / f"smard_wind_{k}.csv",
                        lambda a, b, k=k: smard_gen._download(smard_gen.MODULES[f"wind_{k}"], a, b))
    A.ensure_own_load(D)
    for k in ("onshore", "offshore"):
        C.build(k, refresh=True); W.build(k, refresh=True)
    A.mark_prepared(TAG, D)


def predict(D: date, kind: str, refresh: bool = True) -> np.ndarray:
    import torch
    if refresh and not A.is_prepared(TAG, D):
        refresh_data(D)
    A.ensure_own_load(D)
    R = m09.Runner(kind, rl="own")
    F = R.F; days = F["days"]; Dt = pd.Timestamp(D)
    if Dt not in days or not R.ok[days.get_loc(Dt)]:
        raise RuntimeError(f"wind {kind} inputs for {D} incomplete (weather / load forecast / capacity)")
    i = days.get_loc(Dt); idx = np.where(C.train_mask(F, Dt, R.ok))[0]
    A.log(f"  wind {kind} 09+RL(own load): {len(idx)} training days up to {days[idx[-1]].date()}")
    preds = []
    for seed in range(m09.SEEDS):
        net, ep = m09.train(R.Xt, R.Ct, R.Yt, R.Mt, idx, WD[kind], seed)
        with torch.no_grad(): preds.append(net(R.Xt[[i]], R.Ct[[i]]).cpu().numpy()[0] * R.sc)
        A.log(f"    seed {seed}: {ep} epochs, a0 {net.a0:.3f}")
    return np.clip(np.mean(preds, 0), 0, None)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":                         # data + caches only (used by price.py)
        refresh_data(date.fromisoformat(sys.argv[2]))
    else:
        A.cli(predict)
