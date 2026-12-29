"""
Solar 02 — Kalman filter: dynamic linear regression with random-walk coefficients (raw MW, NO capacity data).

    state     θ_d = θ_{d−1} + η_d ,      η ~ N(0, q·I)            (coefficients drift slowly: new capacity,
    observe   y_{d,k} = φ_{d,k}ᵀ θ_d + ε, ε ~ N(0, r)               seasonal panel geometry, soiling, …)
    φ = [GHI, DHI, GHI·T, GHI_cs] ⊗ [1, sin h, cos h]   (12 features, radiation in kW/m², y in 10 GW)

One sequential pass over all days (information form update with the ~50 daytime quarter-hours of day d);
the forecast for D uses θ after day D−2 only. q/r chosen on validation. Night forced to 0.
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import common as C

HERE = Path(__file__).parent
R_OBS = 0.05 ** 2            # observation noise: 0.05 × 10 GW = 500 MW


def design(F):
    X3, names = C.slot_features(F); g = {n: X3[..., i] for i, n in enumerate(names)}
    ghi, dhi, cs = g["ghi"] / 1000, g["dhi"] / 1000, g["cs"] / 1000
    phys = [ghi, dhi, ghi * g["temp"] / 25, cs]
    return np.stack([p * b for p in phys for b in [np.ones_like(ghi), g["sin_h"], g["cos_h"]]], -1)


def filter_states(F, q):
    """θ after each day (index = day position), using only that day's and earlier observations."""
    Phi = design(F); y = F["Y"].values / 1e4; day = ~C.night(F); ok = C.weather_ok(F) & np.isfinite(y).all(1)
    m = Phi.shape[-1]; theta = np.zeros(m); P = np.eye(m) * 10.0; out = np.full((len(y), m), np.nan)
    for d in range(len(y)):
        P = P + q * np.eye(m)
        if ok[d]:
            H, z = Phi[d][day[d]], y[d][day[d]]
            Pi = np.linalg.inv(P); P = np.linalg.inv(Pi + H.T @ H / R_OBS)
            theta = P @ (Pi @ theta + H.T @ z / R_OBS)
        out[d] = theta
    return out, Phi, day


def make(F, q):
    states, Phi, day = filter_states(F, q); days = F["days"]
    def factory():
        def f(D):
            i = days.get_loc(D); th = states[i - 2]                         # θ after day D−2
            return np.where(day[i], Phi[i] @ th * 1e4, 0.0)
        return f
    return factory


if __name__ == "__main__":
    t0 = time.time(); F = C.build(); grid = {}
    for q in [1e-7, 1e-6, 1e-5, 1e-4, 1e-3]:
        grid[q] = C.val_score(make(F, q), F, n_jobs=1)["val_long"]; print(f"q={q:g}: val_long {grid[q]:.0f}", flush=True)
    q = min(grid, key=grid.get); sel = time.time() - t0
    C.final(f"02 Kalman dynamic regression (q={q:g}, no capacity data)", make(F, q), F, HERE, n_jobs=1,
            extra={"chosen": f"q={q:g}", "grid": grid, "select_s": round(sel, 1)})
