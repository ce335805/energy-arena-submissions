"""
01 — ridge regression on power-curve features (pointwise: one row per quarter-hour).

    cf_{D,k} = Y/cap ≈ Σ_j Σ_b w_jb · φ_j(D,k) · β_b(D,k)
    φ = [pc8, pc10, pc12, pc14, regional pc12, storm share, pc12·T, pc12·shear, pc12·u, pc12·v, pc12·GHI, pc12·weekend]
    β = [1, sin h, cos h, sin doy, cos doy]         (diurnal stability / season modulate the conversion)
Linear in w → closed form. Refit weekly on days ≤ D−2. α on validation.
"""
import time
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import common as C


def design(F):
    X3, names = C.slot_features(F); g = {n: X3[..., i] for i, n in enumerate(names)}
    wk = np.maximum(g["sat"], np.maximum(g["sun"], g["pub"])); p = g["pc12"]
    phys = [g[f"pc{r}"] for r in C.RATED] + [g[f"pc12_{r}"] for r in F["regions"]] + [
        g["storm"], p * g["temp"] / 10, p * g["shear"], p * g["u"] / 10, p * g["v"] / 10, p * g["ghi"] / 1000, p * wk]
    basis = [np.ones_like(p), g["sin_h"], g["cos_h"], g["sin_doy"], g["cos_doy"]]
    return np.stack([a * b for a in phys for b in basis], -1)


def make(F, alpha):
    Z = design(F); cf = F["Y"].values / F["cap"].values[:, None]; days = F["days"]
    Z = np.nan_to_num(Z)

    def fit(D):
        m = C.train_mask(F, D); X, y = Z[m].reshape(-1, Z.shape[-1]), cf[m].reshape(-1)
        sc = StandardScaler().fit(X); return sc, Ridge(alpha=alpha).fit(sc.transform(X), y)

    def factory():
        ref = C.Refit(fit)
        def f(D):
            sc, r = ref(D); i = days.get_loc(D); return r.predict(sc.transform(Z[i])) * F["cap"].iloc[i]
        return f
    return factory


def main(kind, out):
    t0 = time.time(); F = C.build(kind); grid = {}
    for a in [1, 100, 1e4, 1e5, 1e6]:
        grid[a] = C.val_score(make(F, a), F)["val_long"]; print(f"alpha={a:g}: val_long {grid[a]:.0f}", flush=True)
    a = min(grid, key=grid.get)
    C.final(f"01 ridge, power-curve features (α={a:g})", make(F, a), F, out,
            extra={"chosen": f"alpha={a:g}", "grid": grid, "select_s": round(time.time() - t0, 1)})
