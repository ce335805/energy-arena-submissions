"""
Solar 01 — ridge regression on physically motivated features (pointwise: one row per daytime quarter-hour).

    cf_{D,k} = Y_{D,k} / cap(D) ≈ Σ_j Σ_b  w_{jb} · φ_j(D,k) · β_b(D,k)
    φ = [GHI, DHI, beam, GHI·T, GHI·snow3, GHI_cs, GHI·weekend/holiday]           (radiation drives output; T: panel efficiency; snow)
    β = [1, sin h, cos h, sin 2h, cos 2h, sin doy, cos doy]   (orientation / season modulate the conversion)

Linear in w → closed-form ridge. Night (clear-sky ≈ 0) is forced to 0. Refit weekly on days ≤ D−2.
α chosen on the validation blocks.
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import common as C

HERE = Path(__file__).parent


def design(F):
    X3, names = C.slot_features(F); g = {n: X3[..., i] for i, n in enumerate(names)}
    wk = np.maximum(g["sat"], np.maximum(g["sun"], g["pub"]))                  # low-demand day → curtailment
    phys = [g["ghi"], g["dhi"], g["beam"], g["ghi"] * g["temp"], g["ghi"] * g["snow3"], g["cs"], g["ghi"] * wk]
    h2s, h2c = 2 * g["sin_h"] * g["cos_h"], g["cos_h"] ** 2 - g["sin_h"] ** 2
    basis = [np.ones_like(g["ghi"]), g["sin_h"], g["cos_h"], h2s, h2c, g["sin_doy"], g["cos_doy"]]
    return np.stack([p * b for p in phys for b in basis], -1)              # (days, 96, 49)


def make(F, alpha):
    Z = design(F); cf = F["Y"].values / F["cap"].values[:, None]; day = ~C.night(F)
    days = F["days"]

    def fit(D):
        m = C.train_mask(F, D)
        X, y = Z[m][day[m]], cf[m][day[m]]
        sc = StandardScaler().fit(X)
        return sc, Ridge(alpha=alpha).fit(sc.transform(X), y)

    def factory():
        ref = C.Refit(fit)
        def f(D):
            sc, r = ref(D); i = days.get_loc(D)
            yh = r.predict(sc.transform(Z[i])) * F["cap"].iloc[i]
            return np.where(day[i], yh, 0.0)
        return f
    return factory


if __name__ == "__main__":
    t0 = time.time(); F = C.build(); grid = {}
    for a in [10, 1e3, 1e4, 1e5]:
        grid[a] = C.val_score(make(F, a), F)["val_long"]; print(f"alpha={a}: val_long {grid[a]:.0f}", flush=True)
    a = min(grid, key=grid.get); sel = time.time() - t0
    C.final(f"01 ridge, physical features (α={a:g})", make(F, a), F, HERE,
            extra={"chosen": f"alpha={a:g}", "grid": grid, "select_s": round(sel, 1)})
