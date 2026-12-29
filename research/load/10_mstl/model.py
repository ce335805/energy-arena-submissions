"""
Model 10 — MSTL: classical multi-seasonal decomposition + a simple forecaster for the rest.

Decompose the last W weeks of the quarter-hour series (shared/sequence.py):

    y_t = T_t + S⁽⁹⁶⁾_t + S⁽⁶⁷²⁾_t + R_t          trend + daily + weekly season + remainder

(MSTL = STL applied iteratively per period; STL = LOESS smoothing of trend and seasonal sub-series.)
Forecast the h = 192 steps after the end of day D−2, keep the last 96 (day D):

    seasonal:   Ŝ⁽ᵖ⁾_{n+h} = S⁽ᵖ⁾_{n−p+(h mod p)}            repeat the last period ("seasonal naive per component")
    rest  z_t = T_t + R_t, two variants:
      10a  damped Holt (exponential smoothing with damped linear trend)       — no external information
      10b  daily-level dynamic regression (OLS over the context days d, z̄_d = daily mean of z):
               z̄_d = c + φ·z̄_{d−2} + β·HDD̄_d + γ₁·hol_d + γ₂·hol_near_d + γ₃·dec24/31_d
           direct 2-step AR (z̄_{D−1} is unknown at the deadline); ẑ = z̄̂_D, flat over the day
           (MSTL already supplies the intraday shape). lstsq gives the min-norm solution, so a regressor that is
           identically 0 in the context (no holiday in the window) gets coefficient 0 instead of an arbitrary one.
           Why not SARIMAX at 15-min resolution: tried first; φ ends up at the unit root and β is identified only
           from intraday HDD wiggles → β_HDD ≈ 5,300 MW/K (10× too big) and exploding 192-step forecasts.

Fitted fresh for every target day from the information set only (no state). Hyper-parameters (W, variant)
are chosen on the 4 validation blocks (shared/protocol.py), never on test.
Weather = actual temperature ("oracle"), as in 03–09.

Expected weakness: holidays. The weekly component is an average over W weeks and repeats blindly; only 10b
gets told "this is a holiday" via the regressors.
"""
from __future__ import annotations
import itertools, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from statsmodels.tsa.seasonal import MSTL
from statsmodels.tsa.holtwinters import ExponentialSmoothing

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared import protocol, sequence as sq       # noqa: E402
from shared.backtest import run                  # noqa: E402

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
PERIODS = (96, 672)


def seasonal_forecast(S: np.ndarray, h: int) -> np.ndarray:
    """S: (n, len(PERIODS)) seasonal components → (h,) sum of each component repeated with its own period."""
    n = len(S); out = np.zeros(h)
    for c, p in enumerate(PERIODS):
        out += S[n - p + (np.arange(h) % p), c]
    return out


def make(F: dict, weeks: int, variant: str):
    y = sq.flat(F["Y"]); days = F["days"]
    cal = F["calendar"]
    Xd = np.column_stack([F["weather"].values.mean(1), cal.pub_D, cal.pub_prev + cal.pub_next, cal.dec24 + cal.dec31])
    n_ctx = weeks * 672

    def forecast(history, D):
        i = days.get_loc(pd.Timestamp(D)); end, hend = sq.cut(i)
        yc = y[end - n_ctx: end]
        res = MSTL(yc, periods=PERIODS).fit()
        S = np.asarray(res.seasonal).reshape(len(yc), -1)
        z = yc - S.sum(1)                                           # T + R
        if variant == "a":
            zf = ExponentialSmoothing(z, trend="add", damped_trend=True).fit().forecast(sq.H)
        else:
            zd = z.reshape(-1, 96).mean(1)                          # daily means of the context days
            d0 = i - 1 - len(zd)                                    # day index of zd[0]
            rows = np.arange(2, len(zd))
            A = np.column_stack([np.ones(len(rows)), zd[rows - 2], Xd[d0 + rows]])
            w, *_ = np.linalg.lstsq(A, zd[rows], rcond=None)
            forecast.w = w
            zD = np.r_[1.0, zd[-1], Xd[i]] @ w                     # z̄_{D−2} = last context day
            zf = np.full(sq.H, zD)
        return (seasonal_forecast(S, sq.H) + zf)[-96:]
    return forecast


if __name__ == "__main__":
    F, Yd = protocol.load_features()
    GRID = HERE / "grid_validation.csv"; rows = []
    if not GRID.exists():
        for variant, weeks in itertools.product(["a", "b"], [4, 8, 16]):
            t = time.time()
            v, per = protocol.val_long(lambda: make(F, weeks, variant), Yd)
            rows.append({"variant": variant, "weeks": weeks, "val_long": v, **per})
            print(rows[-1], f"{time.time() - t:.0f}s", flush=True)
        pd.DataFrame(rows).sort_values("val_long").to_csv(GRID, index=False)
    G = pd.read_csv(GRID); b = G.iloc[0]
    print("\nvalidation grid:\n", G.round(0).to_string(index=False))
    label = {"a": "damped Holt", "b": "daily dyn. regression"}[b.variant]
    run(make(F, int(b.weeks), b.variant), f"10 MSTL + {label} ({int(b.weeks)} wk context)", HERE, Y=Yd, test_days=protocol.TEST)
    pd.Series(b).to_csv(HERE / "chosen.csv")
