"""
Solar 08 — physics-informed: P_phys from MaStR capacity (A) × per-cell weather forecasts (B) × pvlib PV model (C),
see pvphys.py. P_phys is already "MW expected" — the statistical layer on top only corrects it.

Variants (each in its own subfolder, all with hyper-parameters chosen on validation only):
  physics_gain   ŷ = g(D) · P_phys,  g = Σ y P / Σ P² over the trailing W days ≤ D−2       (pure physics + 1 number)
  kalman         y = φᵀθ_d + ε,  φ = [P_ground, P_roof] ⊗ [1, sin h, cos h] + regional P (S/W/N/E) + P_noclip; θ random walk
  ridge          cf_mastr = y / cap_mastr(D) on [P/cap, P_noclip/cap, P_ground/cap, P_roof/cap, regional P/cap, snow, weekend, GHI, cs] ⊗
                 [1, sin h, cos h, sin doy, cos doy]
  gbdt           solar 03 features + P_phys/cap, P_noclip/cap, P_ground/cap, P_roof/cap, regional P/cap, capacity-weighted POA; target cf_mastr
  ens_06         ½ (06 Chronos+MLP + best physics variant) — not part of the "08" row (it needs Chronos)
  A_only_ridge / A_only_gbdt   ablation: methods 01 / 03 unchanged, only the capacity proxy replaced by MaStR (A)
The variant with the best val_long is also written to 08_pvphys/ itself (the "method 08" row).
"""
import importlib.util, json, shutil, sys, time
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import common as C
import pvphys

R_OBS = 0.05 ** 2


def load():
    F = C.build(); Ph = pvphys.build(); M = Ph["M"]; days = F["days"]
    G = {k: M[k].reindex(days).values for k in M}
    G["cap"] = Ph["cap_ac"].reindex(days).values                       # MW AC known at D (registered ≤ D−2)
    G["ok"] = np.isfinite(np.hstack([G[k] for k in ["P", "P_noclip"]])).all(1)
    return F, G, Ph


def _module(folder):
    spec = importlib.util.spec_from_file_location(f"m_{folder}", HERE.parent / folder / "model.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


# ── variants ───────────────────────────────────────────────────────────────────────────────────────────
def make_gain(F, G, W):
    days, Y, P, day = F["days"], F["Y"].values, G["P"], ~C.night(F)
    def factory():
        def f(D):
            i = days.get_loc(D); m = C.train_mask(F, D, G["ok"])
            if W: m &= np.asarray(days > D - pd.Timedelta(days=W + 2))
            p, y = P[m][day[m]], Y[m][day[m]]
            g = (p * y).sum() / (p * p).sum()
            return np.where(day[i], g * P[i], 0.0)
        return f
    return factory


def kalman_design(F, G):
    X3, names = C.slot_features(F); s, c = X3[..., names.index("sin_h")], X3[..., names.index("cos_h")]
    grp = [G["P_F"] / 1e4, G["P_R"] / 1e4]
    return np.stack([p * b for p in grp for b in [np.ones_like(s), s, c]]
                    + [G[f"P_{r}"] / 1e4 for r in C.REGIONS] + [G["P_noclip"] / 1e4], -1)


def make_kalman(F, G, q):
    Phi = np.nan_to_num(kalman_design(F, G)); y = F["Y"].values / 1e4; day = ~C.night(F)
    ok = C.weather_ok(F) & G["ok"] & np.isfinite(y).all(1)
    m = Phi.shape[-1]; theta = np.zeros(m); theta[[0, 3]] = 1.0            # prior: physics is right (gain 1)
    P = np.eye(m) * 1.0; states = np.full((len(y), m), np.nan)
    for d in range(len(y)):
        P = P + q * np.eye(m)
        if ok[d]:
            H, z = Phi[d][day[d]], y[d][day[d]]
            Pi = np.linalg.inv(P); P = np.linalg.inv(Pi + H.T @ H / R_OBS); theta = P @ (Pi @ theta + H.T @ z / R_OBS)
        states[d] = theta
    days = F["days"]
    def factory():
        def f(D):
            i = days.get_loc(D)
            return np.where(day[i], Phi[i] @ states[i - 2] * 1e4, 0.0)
        return f
    return factory


def ridge_design(F, G):
    X3, names = C.slot_features(F); g = {n: X3[..., i] for i, n in enumerate(names)}
    cap = G["cap"][:, None]; wk = np.maximum(g["sat"], np.maximum(g["sun"], g["pub"]))
    pc = G["P"] / cap
    phys = [pc, G["P_noclip"] / cap, G["P_F"] / cap, G["P_R"] / cap, *[G[f"P_{r}"] / cap for r in C.REGIONS],
            pc * g["snow3"], pc * wk,
            g["ghi"] / 1000, g["cs"] / 1000]
    basis = [np.ones_like(pc), g["sin_h"], g["cos_h"], g["sin_doy"], g["cos_doy"]]
    return np.nan_to_num(np.stack([p * b for p in phys for b in basis], -1))


def make_ridge(F, G, alpha):
    Z = ridge_design(F, G); cf = F["Y"].values / G["cap"][:, None]; day = ~C.night(F); days = F["days"]
    def fit(D):
        m = C.train_mask(F, D, G["ok"]); X, y = Z[m][day[m]], cf[m][day[m]]
        sc = StandardScaler().fit(X); return sc, Ridge(alpha=alpha).fit(sc.transform(X), y)
    def factory():
        ref = C.Refit(fit)
        def f(D):
            sc, r = ref(D); i = days.get_loc(D)
            return np.where(day[i], r.predict(sc.transform(Z[i])) * G["cap"][i], 0.0)
        return f
    return factory


GBDT = {"small (300 it, lr .05)": dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40),
        "large (1000 it, lr .03)": dict(max_iter=1000, learning_rate=0.03, max_leaf_nodes=63, min_samples_leaf=40)}


def make_gbdt(F, G, cfg):
    X3, _ = C.slot_features(F); cap = G["cap"][:, None]
    extra = np.stack([G["P"] / cap, G["P_noclip"] / cap, G["P_F"] / cap, G["P_R"] / cap, *[G[f"P_{r}"] / cap for r in C.REGIONS], G["poa"]], -1)
    X = np.concatenate([X3, extra], -1); cf = F["Y"].values / cap; day = ~C.night(F); days = F["days"]
    def fit(D):
        m = C.train_mask(F, D, G["ok"])
        return HistGradientBoostingRegressor(l2_regularization=1.0, random_state=0, **GBDT[cfg]).fit(X[m][day[m]], cf[m][day[m]])
    def factory():
        ref = C.Refit(fit)
        def f(D):
            i = days.get_loc(D)
            return np.where(day[i], ref(D).predict(X[i]) * G["cap"][i], 0.0)
        return f
    return factory


def a_only(F, G, folder):
    """Ablation A: method 01 / 03 exactly as before, only F['cap'] (ENTSO-E yearly proxy) → MaStR daily capacity."""
    FA = {**F, "cap": pd.Series(G["cap"], index=F["days"])}
    mod = _module(folder)
    return FA, (lambda arg: mod.make(FA, arg))


# ── driver ─────────────────────────────────────────────────────────────────────────────────────────────
def select_and_run(name, title, mk, grid_vals, F, n_jobs=4, fmt=str):
    t0 = time.time(); grid = {}
    for v in grid_vals:
        grid[fmt(v)] = C.val_score(mk(v), F, n_jobs=n_jobs)["val_long"]; print(f"{name} {fmt(v)}: {grid[fmt(v)]:.0f}", flush=True)
    best = min(grid, key=grid.get); v = grid_vals[[fmt(x) for x in grid_vals].index(best)]
    return C.final(f"08 {title} ({best})", mk(v), F, HERE / name, n_jobs=max(n_jobs, 1),
                   extra={"chosen": best, "grid": grid, "select_s": round(time.time() - t0, 1)})


if __name__ == "__main__":
    which = sys.argv[1:] or ["physics_gain", "kalman", "ridge", "gbdt", "A_only_ridge", "A_only_gbdt"]
    F, G, Ph = load(); out = {}
    for w in which:
        if w == "physics_gain":
            out[w] = select_and_run(w, "physics × gain", lambda W: make_gain(F, G, W), [7, 14, 28, 56, 0], F,
                                    fmt=lambda W: f"W={W or 'all'}d")
        elif w == "kalman":
            out[w] = select_and_run(w, "physics + Kalman", lambda q: make_kalman(F, G, q), [1e-9, 1e-8, 1e-7, 1e-6, 1e-5],
                                    F, n_jobs=1, fmt=lambda q: f"q={q:g}")
        elif w == "ridge":
            out[w] = select_and_run(w, "physics + ridge", lambda a: make_ridge(F, G, a), [0.1, 1, 10, 100, 1e3], F,
                                    fmt=lambda a: f"alpha={a:g}")
        elif w == "gbdt":
            out[w] = select_and_run(w, "physics + GBDT", lambda c: make_gbdt(F, G, c), list(GBDT), F)
        elif w.startswith("A_only"):
            folder = "01_ridge" if w.endswith("ridge") else "03_gbdt"
            FA, mk = a_only(F, G, folder)
            vals = [10, 1e3, 1e4, 1e5] if folder == "01_ridge" else list(_module("03_gbdt").CONFIGS)
            out[w] = select_and_run(w, f"A only: {folder} with MaStR capacity", mk, vals, FA, fmt=lambda v: f"{v:g}" if
                                    isinstance(v, float | int) else v)
        elif w == "ens_06":
            # average of 06 (Chronos + MLP, best old method) with the best physics variant, picked on val_long
            phys = {p.parent.name: json.loads(p.read_text())["val_long"] for p in HERE.glob("*/summary.json")
                    if p.parent.name in ("physics_gain", "kalman", "ridge", "gbdt")}
            b = min(phys, key=phys.get)
            fa = {pd.Timestamp(d): g.sort_values("slot").forecast.values
                  for d, g in pd.read_csv(HERE.parent / "06_chronos_mlp" / "forecasts.csv").groupby("day")}
            fb = {pd.Timestamp(d): g.sort_values("slot").forecast.values
                  for d, g in pd.read_csv(HERE / b / "forecasts.csv").groupby("day")}
            out[w] = C.final(f"08 ensemble: ½ (06_chronos_mlp + 08 {b})", lambda: (lambda D: (fa[D] + fb[D]) / 2), F,
                             HERE / w, n_jobs=1, extra={"members": ["06_chronos_mlp", f"08_pvphys/{b}"]})
    # method 08 row = best non-ablation, non-ensemble variant by validation
    summ = {p.parent.name: json.loads(p.read_text()) for p in HERE.glob("*/summary.json") if not p.parent.name.startswith(("A_", "ens"))}
    if summ:
        best = min(summ, key=lambda k: summ[k]["val_long"])
        for f in ["forecasts.csv", "curves_all_windows.png", "example_days.png", "daily_rmse.png"]:
            shutil.copy(HERE / best / f, HERE / f)
        s = {**summ[best], "method": f"08 physics-informed: best variant = {best}", "variant": best}
        (HERE / "summary.json").write_text(json.dumps(s, indent=1, default=str)); print("08 =", best)
