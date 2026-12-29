"""
Model 09 — analog baseline + MLP on the residual.

  1. Baseline B_D (96-vector): level-scaled average of the k most similar PAST days (as in model 07):
         B_D = L_D · mean_j s_{d_j},   L = median daily mean of days D−8..D−2 (carries the long-run trend),
         s_d = Y[d]/L_d.   Similar = same day type (Mon|Tue–Thu|Fri|Sat|Sun|holiday|Dec24|Dec31),
         close in HDD, season, school-holiday, holiday-neighbours, age.  Candidates d ≤ D−2, ALL history (2018-10+).
  2. Weather adjustment: the MLP gets ΔHDD = HDD_D − mean HDD of the analog days (96 slots), so it can learn
     "today is 4 K colder than the days I averaged → +x MW".
  3. MLP (128 ReLU, as model 05) predicts the residual  R_D = Y[D] − B_D.
         ŷ_D = B_D + f_θ(calendar, HDD_D, ΔHDD, daylight, B_D, R_{D−2})
     R_{D−2} = how much the baseline missed two days ago (known at forecast time) = a drift/level sensor.
B_i for every day i only uses days ≤ i−2, so the residual table is causal and can be computed once.
Weather for D is the actual temperature ("oracle"), as in models 03–08.
"""
from __future__ import annotations
import importlib.util, itertools, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.neural_network import MLPRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))           # research/ (for shared/)
from shared import protocol                      # noqa: E402
from shared.backtest import run                  # noqa: E402

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
_s = importlib.util.spec_from_file_location("analog07", ROOT / "07_analog" / "model.py")
analog07 = importlib.util.module_from_spec(_s); _s.loader.exec_module(analog07)

HIDDEN, ALPHA, SEEDS, REFIT_EVERY, MIN_TRAIN_DAY = (128,), 1e-2, 3, 7, 90
SEED_OFFSET = 0



def analog_table(F: dict, k: int, season: float, tau: float):
    """For every day i: baseline B[i] (96), mean analog HDD Hn[i] (96). Uses candidates j ≤ i−2 only."""
    days = F["days"]; Y = F["Y"].values; cal = F["calendar"]; W = F["weather"].values
    dm = np.nanmean(Y, axis=1)
    L = np.full(len(days), np.nan)
    for i in range(8, len(days)):
        L[i] = np.median(dm[i - 8: i - 1])
    S = Y / L[:, None]
    hdd = np.nanmean(W, axis=1); hdd_prev = np.r_[np.nan, hdd[:-1]]
    doy = days.dayofyear.values.astype(float); year = days.year.values + doy / 366.0
    grp = analog07.day_groups(cal); sch = cal.school.values; pp, pn = cal.pub_prev.values, cal.pub_next.values
    B = np.full(Y.shape, np.nan); Hn = np.full(Y.shape, np.nan)
    for i in range(MIN_TRAIN_DAY, len(days)):
        j = np.arange(0, i - 1)
        j = j[(grp[j] == grp[i]) & np.isfinite(S[j]).all(1) & np.isfinite(hdd[j]) & np.isfinite(hdd_prev[j])]
        if len(j) < 1 or not np.isfinite(L[i]) or not np.isfinite(hdd[i]) or not np.isfinite(hdd_prev[i]):
            continue
        dd = np.abs(doy[j] - doy[i]); dd = np.minimum(dd, 365.25 - dd)
        d2 = (((hdd[j] - hdd[i]) / 3) ** 2 + ((hdd_prev[j] - hdd_prev[i]) / 3) ** 2 + (dd / season) ** 2
              + ((sch[j] - sch[i]) / 0.5) ** 2 + ((np.abs(pp[j] - pp[i]) + np.abs(pn[j] - pn[i])) / 0.5) ** 2
              + ((year[i] - year[j]) / tau) ** 2)
        near = j[np.argsort(d2)[:k]]
        B[i] = L[i] * S[near].mean(0); Hn[i] = W[near].mean(0)
    return B, Hn


def _trail_mean(v, a, b):
    """mean of v over days i−a … i−b (inclusive), NaN-aware; NaN if no data."""
    out = np.full(len(v), np.nan)
    for i in range(a, len(v)):
        w = v[i - a: i - b + 1]
        if np.isfinite(w).any(): out[i] = np.nanmean(w)
    return out


def level_features(Y):
    """Slow level indicators from daily means, causal (only days ≤ i−2). Missing history → 0 ("no change")."""
    dm = np.nanmean(Y, axis=1)
    m28, m365 = _trail_mean(dm, 29, 2), _trail_mean(dm, 366, 2)
    lag = lambda v, n: np.r_[np.full(n, np.nan), v[:-n]]
    f = np.column_stack([np.log(m28 / lag(m28, 364)),            # year-over-year change of the recent level
                         np.log(m28 / m365),                      # recent level vs 1-year level
                         np.log(m365 / lag(m365, 364))])          # change of the 1-year level over a year
    return np.nan_to_num(f, nan=0.0)


def trailing_residuals(R):
    """Mean baseline residual per slot-averaged day over the last 7 / 28 / 90 days (ending D−2)."""
    r = np.nanmean(R, axis=1)
    return np.nan_to_num(np.column_stack([_trail_mean(r, 8, 2), _trail_mean(r, 29, 2), _trail_mean(r, 91, 2)]), nan=0.0)


def baseline_only(F, tab):
    B, _ = tab; days = F["days"]
    return lambda history, D: B[days.get_loc(pd.Timestamp(D))]


def make_model(F, tab, parts=("dHDD", "resid")):
    """parts: which extra inputs the MLP sees on top of calendar + HDD + daylight + baseline."""
    B, Hn = tab; days = F["days"]; Y = F["Y"].values
    R = Y - B                                                    # residual table (NaN where no baseline)
    R2 = np.vstack([np.full((2, 96), np.nan), R[:-2]])           # R_{D−2}
    blocks = [F["calendar"].values, F["weather"].values, F["daylight"].values, B]
    if "dHDD" in parts: blocks.append(F["weather"].values - Hn)
    if "resid" in parts: blocks.append(R2)
    if "year" in parts: blocks.append(((days.year + days.dayofyear / 366.0).values - 2022.0)[:, None])   # linear trend input
    if "level" in parts: blocks.append(level_features(Y))
    if "trail" in parts: blocks.append(trailing_residuals(R))
    X = np.hstack(blocks); state = {}

    def fit(last_train):
        m = (days <= last_train) & (np.arange(len(days)) >= MIN_TRAIN_DAY) & np.isfinite(X).all(1) & np.isfinite(R).all(1)
        mu, sd = X[m].mean(0), X[m].std(0) + 1e-6
        tm, ts = R[m].mean(0), R[m].std(0) + 1e-6
        nets = [MLPRegressor(hidden_layer_sizes=HIDDEN, activation="relu", alpha=ALPHA, max_iter=300, random_state=SEED_OFFSET + s,
                             learning_rate_init=1e-3).fit((X[m] - mu) / sd, (R[m] - tm) / ts) for s in range(SEEDS)]
        return nets, mu, sd, tm, ts

    def forecast(history, D):
        Dt = pd.Timestamp(D)
        if "fit_D" not in state or (Dt - state["fit_D"]).days >= REFIT_EVERY:
            state["model"], state["fit_D"] = fit(Dt - pd.Timedelta(days=2)), Dt
        nets, mu, sd, tm, ts = state["model"]; i = days.get_loc(Dt)
        z = (X[i] - mu) / sd
        return B[i] + np.mean([n.predict(z[None])[0] for n in nets], axis=0) * ts + tm
    return forecast


if __name__ == "__main__":
    F, Yd = protocol.load_features()
    # 1) baseline alone: choose k, τ on validation (cheap: no fitting)
    rows = []
    for k, tau in itertools.product([3, 5, 10, 20], [3, 100]):
        tab = analog_table(F, k, 30, tau)
        v, per = protocol.val_long(lambda: baseline_only(F, tab), Yd)
        rows.append({"k": k, "tau_years": tau, "val_long": v, **per}); print(rows[-1], flush=True)
    G = pd.DataFrame(rows).sort_values("val_long"); G.to_csv(HERE / "grid_baseline.csv", index=False)
    b = G.iloc[0]; k, tau = int(b.k), float(b.tau_years); tab = analog_table(F, k, 30, tau)
    run(baseline_only(F, tab), f"09a analog baseline only (k={k}, all history)", HERE / "09a_baseline_only", Y=Yd, test_days=protocol.TEST)
    # 2) MLP on top
    out = []
    for name, parts in {"09b net: no ΔHDD, no R(D−2)": (), "09c net: +ΔHDD": ("dHDD",), "09d net: +ΔHDD +R(D−2)": ("dHDD", "resid")}.items():
        v, per = protocol.val_long(lambda: make_model(F, tab, parts), Yd)
        out.append({"variant": name, "parts": "+".join(parts), "val_long": v, **per}); print(out[-1], flush=True)
    V = pd.DataFrame(out); V.to_csv(HERE / "variants_validation.csv", index=False)
    best = V.sort_values("val_long").iloc[0]; parts = tuple(p for p in best.parts.split("+") if p)
    print("\nchosen on validation:", best.variant, flush=True)
    run(make_model(F, tab, parts), f"09 analog baseline + MLP ({best.variant[:3]}, k={k})", HERE, Y=Yd, test_days=protocol.TEST)
    pd.Series({"k": k, "tau": tau, "variant": best.variant, "val_long": best.val_long}).to_csv(HERE / "chosen.csv")
