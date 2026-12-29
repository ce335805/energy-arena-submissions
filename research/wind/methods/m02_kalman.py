"""
02 — Kalman filter: dynamic linear regression with random-walk coefficients (raw MW, NO capacity data).

    θ_d = θ_{d−1} + η_d,  η ~ N(0, q·I);      y_{d,k} = φ_{d,k}ᵀ θ_d + ε,  ε ~ N(0, r)
    φ = [1, pc8, pc10, pc12, pc14, storm] ⊗ [1, sin h, cos h]   (y in units of 10 GW)
Adapts to new capacity, curtailment habits, power-curve drift. q chosen on validation.
"""
import time
import numpy as np
import common as C

R_OBS = 0.1 ** 2           # 0.1 × 10 GW = 1 GW observation noise


def design(F):
    X3, names = C.slot_features(F); g = {n: X3[..., i] for i, n in enumerate(names)}
    phys = [np.ones_like(g["pc12"])] + [g[f"pc{r}"] for r in C.RATED] + [g["storm"]]
    return np.stack([p * b for p in phys for b in [np.ones_like(g["pc12"]), g["sin_h"], g["cos_h"]]], -1)


def filter_states(F, q):
    Phi = np.nan_to_num(design(F)); y = F["Y"].values / 1e4; ok = C.weather_ok(F) & np.isfinite(y).all(1)
    m = Phi.shape[-1]; theta = np.zeros(m); P = np.eye(m) * 10.0; out = np.full((len(y), m), np.nan)
    for d in range(len(y)):
        P = P + q * np.eye(m)
        if ok[d]:
            H, z = Phi[d], y[d]; Pi = np.linalg.inv(P); P = np.linalg.inv(Pi + H.T @ H / R_OBS)
            theta = P @ (Pi @ theta + H.T @ z / R_OBS)
        out[d] = theta
    return out, Phi


def make(F, q):
    states, Phi = filter_states(F, q); days = F["days"]
    return lambda: (lambda D: Phi[days.get_loc(D)] @ states[days.get_loc(D) - 2] * 1e4)


def main(kind, out):
    t0 = time.time(); F = C.build(kind); grid = {}
    for q in [1e-7, 1e-6, 1e-5, 1e-4, 1e-3]:
        grid[q] = C.val_score(make(F, q), F, n_jobs=1)["val_long"]; print(f"q={q:g}: val_long {grid[q]:.0f}", flush=True)
    q = min(grid, key=grid.get)
    C.final(f"02 Kalman dynamic regression (q={q:g}, no capacity data)", make(F, q), F, out, n_jobs=1,
            extra={"chosen": f"q={q:g}", "grid": grid, "select_s": round(time.time() - t0, 1)})
