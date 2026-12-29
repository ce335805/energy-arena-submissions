"""
Model 08 — seasonal naive + temperature correction with an ADAPTIVE (Kalman-filtered) state.

  Y[d,k] − Y[d−7,k]  =  β_d · ΔHDD[d,k]  +  γ_d  +  noise            (96 observations per day)

  state x_d = (β_d, γ_d)   β: MW per K of week-over-week cooling,  γ: weekly level shift (MW)
  dynamics   x_d = x_{d−1} + w,  w ~ N(0, diag(qβ², qγ²))             (random walk = "slowly forgetting")
  update     with the 96 observations of day d (information form, 2×2 algebra)
  forecast   ŷ[D,k] = Y[D−7,k] + β̂·ΔHDD[D,k] + γ̂,   (β̂, γ̂) = filtered state of day D−2   (latest complete day)

Compared with model 04 (OLS over a fixed 365-day window, γ ≡ 0) this lets the level drift
and the temperature sensitivity change in time, with only 5 hyper-parameters (qβ, qγ, σ_obs).
Hyper-parameters are chosen on validation days WITHOUT holiday influence (D or D−7 near a holiday);
holidays are out of scope for this model and reported separately.
Holiday-affected days (d, d−7 or their neighbours) are skipped in the update: they are outliers
that would otherwise kick the state around.  The filter is causal: state(D−2) only used Y up to D−2.
q = 0 and σ small = recursive least squares without forgetting (the no-adaptation baseline).
"""
from __future__ import annotations
import itertools, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared import protocol                      # noqa: E402
from shared.backtest import run                  # noqa: E402

HERE = Path(__file__).parent
NAME = "08 Kalman-adaptive seasonal naive"


def filter_states(F: dict, q_beta: float, q_gamma: float, sigma: float):
    days = F["days"]; Y = F["Y"].values; H = F["weather"].values; cal = F["calendar"]
    n = len(days)
    hol = ((cal.pub_D + cal.pub_prev + cal.pub_next).values > 0) | (cal.dec24.values + cal.dec31.values > 0)
    x = np.array([400.0, 0.0]); P = np.diag([300.0 ** 2, 1000.0 ** 2])
    Q = np.diag([q_beta ** 2, q_gamma ** 2]); states = np.full((n, 2), np.nan)
    for d in range(7, n):
        P = P + Q                                               # predict (random walk)
        z = Y[d] - Y[d - 7]; dh = H[d] - H[d - 7]
        if np.isfinite(z).all() and np.isfinite(dh).all() and not (hol[d] or hol[d - 7]):
            A = np.column_stack([dh, np.ones(96)])              # observation matrix 96×2
            Pinv = np.linalg.inv(P)
            Pn = np.linalg.inv(Pinv + A.T @ A / sigma ** 2)
            x = Pn @ (Pinv @ x + A.T @ z / sigma ** 2); P = Pn  # update (information form)
        states[d] = x
    return states


def make(F: dict, q_beta: float, q_gamma: float, sigma: float):
    days = F["days"]; Y = F["Y"].values; H = F["weather"].values
    st = filter_states(F, q_beta, q_gamma, sigma)

    def forecast(history, D):
        i = days.get_loc(pd.Timestamp(D))
        beta, gamma = st[i - 2]                                 # filtered with data up to D−2 only
        return Y[i - 7] + beta * (H[i] - H[i - 7]) + gamma
    return forecast


if __name__ == "__main__":
    F, Yd = protocol.load_features()
    bad = protocol.holiday_affected(F)       # tune on NORMAL days: holiday handling is outside this model
    rows = []
    for qb, qg, s in itertools.product([0, 3], [0, 50, 150, 400, 1000], [500, 1000, 2000, 6000]):
        v, per = protocol.val_long_clean(lambda: make(F, qb, qg, s), Yd, bad)
        rows.append({"q_beta": qb, "q_gamma": qg, "sigma": s, "val_long": v, **per}); print(rows[-1], flush=True)
    G = pd.DataFrame(rows).sort_values("val_long"); G.to_csv(HERE / "grid_validation.csv", index=False)
    best = G.iloc[0]; print("\nbest on validation:\n", best.round(0).to_dict())
    qb, qg, s = float(best.q_beta), float(best.q_gamma), float(best.sigma)
    run(make(F, qb, qg, s), f"08 Kalman seasonal naive (qβ={qb:g}, qγ={qg:g}, σ={s:g})", HERE, Y=Yd, test_days=protocol.TEST)
    pd.Series({"q_beta": qb, "q_gamma": qg, "sigma": s, "val_long": best.val_long}).to_csv(HERE / "chosen.csv")
