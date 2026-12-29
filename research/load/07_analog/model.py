"""
Model 07 — analog / nearest-neighbour forecast (no fitted function, just matching).

  1. Level  L_d = median of the daily means over the 7 days  d−8 … d−2      (known at forecast time)
  2. Shape  s_d = Y[d,:] / L_d                                              (a 96-vector, "day profile relative to level")
  3. For target day D find the k most similar PAST days d ≤ D−2 of the same day type and set

         ŷ_D = L_D · mean_j  s_{d_j}

  Day type (hard match): Mon | Tue–Thu | Fri | Sat | Sun | public holiday | Dec 24 | Dec 31.
  Similarity (soft):     dist² = (ΔHDD_mean/3K)² + (ΔHDD_mean(D−1)/3K)² + (Δseason/S days)²
                                 + (Δschool-holiday share/0.5)² + (Δ[day before/after holiday]/0.5)² + (age/τ years)²
  Hyper-parameters k, S, τ are chosen on the 4 validation blocks (shared/protocol.py), never on test.

Why level-scaling: the load level drifts (2020–2026), so raw old profiles would be biased; the shape is not.
Weather for D is the actual temperature ("oracle"), as in models 03–05.
"""
from __future__ import annotations
import itertools, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared import protocol                      # noqa: E402
from shared.backtest import run                  # noqa: E402

HERE = Path(__file__).parent
NAME = "07 analog (kNN, level-scaled)"


def day_groups(cal: pd.DataFrame) -> np.ndarray:
    wd = cal[["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]].values.argmax(1)
    g = np.select([wd == 0, wd <= 3, wd == 4, wd == 5, wd == 6], [0, 1, 2, 3, 4])
    g = np.where(cal.pub_D.values >= 0.5, 5, g)
    g = np.where(cal.dec24.values == 1, 6, g)
    g = np.where(cal.dec31.values == 1, 7, g)
    return g


def make(F: dict, k: int, season: float, tau: float):
    days = F["days"]; Y = F["Y"].values; cal = F["calendar"]
    dm = np.nanmean(Y, axis=1)                                   # daily mean (NaN for incomplete days)
    L = np.full(len(days), np.nan)
    for i in range(8, len(days)):
        L[i] = np.median(dm[i - 8: i - 1])                       # days i−8 … i−2
    S = Y / L[:, None]
    hdd = np.nanmean(F["weather"].values, axis=1)
    hdd_prev = np.r_[np.nan, hdd[:-1]]
    doy = days.dayofyear.values.astype(float); year = days.year.values + doy / 366.0
    grp = day_groups(cal); sch = cal.school.values; pp, pn = cal.pub_prev.values, cal.pub_next.values

    def forecast(history, D):
        i = days.get_loc(pd.Timestamp(D))
        j = np.arange(0, i - 1)                                  # candidates d ≤ D−2
        j = j[(grp[j] == grp[i]) & np.isfinite(S[j]).all(1) & np.isfinite(hdd[j]) & np.isfinite(hdd_prev[j])]
        dd = np.abs(doy[j] - doy[i]); dd = np.minimum(dd, 365.25 - dd)
        d2 = (((hdd[j] - hdd[i]) / 3) ** 2 + ((hdd_prev[j] - hdd_prev[i]) / 3) ** 2 + (dd / season) ** 2
              + ((sch[j] - sch[i]) / 0.5) ** 2 + ((np.abs(pp[j] - pp[i]) + np.abs(pn[j] - pn[i])) / 0.5) ** 2
              + ((year[i] - year[j]) / tau) ** 2)
        near = j[np.argsort(d2)[:k]]
        return L[i] * S[near].mean(0)
    return forecast


if __name__ == "__main__":
    F, Yd = protocol.load_features()
    rows = []
    for k, season, tau in itertools.product([3, 5, 10, 20], [30, 60, 120], [1.5, 3, 100]):
        v, per = protocol.val_long(lambda: make(F, k, season, tau), Yd)
        rows.append({"k": k, "season_days": season, "tau_years": tau, "val_long": v, **per})
        print(rows[-1], flush=True)
    G = pd.DataFrame(rows).sort_values("val_long"); G.to_csv(HERE / "grid_validation.csv", index=False)
    best = G.iloc[0]; print("\nbest on validation:\n", best.round(0).to_dict())
    k, season, tau = int(best.k), float(best.season_days), float(best.tau_years)
    run(make(F, k, season, tau), f"07 analog kNN (k={k}, S={season:.0f}d, τ={tau:g}y)", HERE, Y=Yd, test_days=protocol.TEST)
    pd.Series({"k": k, "season_days": season, "tau_years": tau, "val_long": best.val_long}).to_csv(HERE / "chosen.csv")
