"""
02 — LEAR: Lasso-Estimated AutoRegressive model (Uniejewski, Weron, Ziel 2016; Lago et al. 2021 benchmark).
One linear model per quarter-hour k (96 models), recalibrated every day on days ≤ D−1:

    ŷ(D,k) = Σ_j β_kj x_j(D,k),     β_k = argmin ‖y_k − X_k β‖² / 2n + α ‖β‖₁   (X, y standardised per slot)

x = price lags (D−1, D−2, D−3, D−7 at k; the whole hourly profile of D−1; D−1 min/max/mean/last),
    load / solar / wind / residual-load forecasts at k, daily RL stats, RL of D−1 and D−7, weekday, holiday.
Price-valued inputs (lags, neighbour prices) are transformed with the same asinh as the target.
The L1 penalty selects the few lags that matter per slot. Optional variance-stabilising transform
    z = asinh((y − med) / MAD)   (prices have heavy tails / negative spikes), forecast back-transformed by sinh.
'02_lear_plus' = same with the extended covariates (gas, CO₂, outages, neighbour prices).
Grid on validation: window (days) × α × transform.
"""
import itertools
import numpy as np
from sklearn.linear_model import Lasso
import common as C


def make(F, X, ok, window, alpha, asinh, pcols):
    """pcols: boolean mask of price-valued feature columns (transformed like the target when asinh=True)."""
    Y = F["Y"].values; days = F["days"]

    def tf(D):
        m = C.train_mask(F, D, ok, window); y = Y[m]
        med = float(np.median(y)); mad = float(np.median(np.abs(y - med))) + 1e-3     # one scale for target + lags
        T = lambda v: np.arcsinh((v - med) / mad)
        Xt = X.copy(); Xt[..., pcols] = T(X[..., pcols])
        return m, T(y), Xt, med, mad

    def fit(D):
        if asinh:
            m, z, Xt, med, mad = tf(D)
        else:
            m = C.train_mask(F, D, ok, window); z, Xt, med, mad = Y[m], X, 0.0, 1.0
        models = []
        for k in range(96):
            A = Xt[m, k]; mu, sd = A.mean(0), A.std(0) + 1e-9; zm, zs = z[:, k].mean(), z[:, k].std() + 1e-9
            r = Lasso(alpha=alpha, max_iter=5000, tol=1e-4).fit((A - mu) / sd, (z[:, k] - zm) / zs)
            models.append((mu, sd, zm, zs, r.coef_, r.intercept_))
        return models, Xt, med, mad, (z.min() - 1, z.max() + 1)

    def factory():
        ref = C.Refit(fit, every=1)
        def f(D):
            models, Xt, med, mad, (lo, hi) = ref(D); i = days.get_loc(D)
            zh = np.array([(((Xt[i, k] - mu) / sd) @ c + b) * zs + zm for k, (mu, sd, zm, zs, c, b) in enumerate(models)])
            return np.sinh(np.clip(zh, lo, hi)) * mad + med if asinh else zh
        return f
    return factory


def main(out):
    ext = out.name.endswith("_plus"); F = C.build(ext); X, names = C.design(F, ext); ok = C.design_ok(X)
    X = np.nan_to_num(X); pcols = np.array([n.startswith(("p_", "nb_")) for n in names])
    grid = {}
    for w, a, t in itertools.product([364, None], [0.003, 0.01, 0.03], [False, True]):
        key = f"window={w or 'all'} α={a:g} asinh={t}"
        grid[key] = C.val_score(make(F, X, ok, w, a, t, pcols), F)["val_long"]; print(f"{key}: val_long {grid[key]:.2f}", flush=True)
    key = min(grid, key=grid.get); w, a, t = [s.split("=")[1] for s in key.split()]
    w = None if w == "all" else int(w)
    C.final(f"02 LEAR{' +ext' if ext else ''} ({key})", make(F, X, ok, w, float(a), t == "True", pcols), F, out,
            extra={"chosen": key, "grid": grid, "features": len(names)})
