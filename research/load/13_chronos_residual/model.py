"""
Model 13 — Chronos-3 zero-shot base + a learned correction on its residual (the 09 idea, with Chronos as base).

    ŷ_D = B_D + f_θ(x_D)          B_D = Chronos median for day D (context: last 91 days up to D−2, cov = full)
                                  f_θ trained on  R_d = Y[d] − B_d  for past days d ≤ D−2

Why: Chronos tracks the recent level/shape very well but has never "seen" a Christmas (its context is 91 days).
A model trained on ~7 years of Chronos residuals can learn exactly those systematic misses (holidays, bridge
days, cold snaps) — and nothing else, since everything Chronos already gets right has residual ≈ 0.

Key requirement: the training residuals must come from base forecasts made EXACTLY as at forecast time
(walk-forward, info ≤ D−2). So we run Chronos once for every day since 2019 and cache it (one call per day,
each with its own 91-day window). Chronos is not fitted on our data, so this table is causal by construction.

Correction variants (chosen on the 4 validation blocks):
    ridge   linear, 96 outputs:  R_D ≈ W·[calendar, HDD(96), daylight(96)]             (09-style but linear)
    mlp     MLP 128 ReLU on the same inputs + B_D                                       (as 09b)
    mlp+R   … + R_{D−2}  (how much Chronos missed two days ago = level/drift sensor)    (as 09d)

Usage:  python model.py MODEL [COVSET] [test]
        MODEL  = chronos-3-tiny (dev) | chronos-3-small (final)
        COVSET = full (default) | weather (hdd only) | hdd_hol (hdd + holiday)     — Chronos covariates
        test   = also run the chosen variant on TEST (only for the final pick; validation-only otherwise)
        output: small+full → this folder (original run); otherwise [dev_]MODEL[_COVSET]/
"""
from __future__ import annotations
import importlib.util, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))           # research/ (for shared/)
from shared import protocol                      # noqa: E402
from shared.backtest import run                  # noqa: E402

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
_s = importlib.util.spec_from_file_location("chronos11", ROOT / "11_chronos" / "model.py")
chronos11 = importlib.util.module_from_spec(_s); _s.loader.exec_module(chronos11)
chronos11.CACHE = HERE / "cache"                 # own cache: one file per (model, year), resumable

CTX = 91
chronos11.COVSETS["hdd_hol"] = ["hdd", "holiday"]   # ablation: drop holiday_near / dec24_31 / school
COVSET = sys.argv[2] if len(sys.argv) > 2 else "full"
assert COVSET in chronos11.COVSETS, COVSET
FIRST_DAY = CTX + 2                              # first day index with a full 91-day context
HIDDEN, SEEDS, REFIT_EVERY, MIN_TRAIN = (128,), 3, 7, 365


def base_table(F: dict, model: str) -> np.ndarray:
    """B[i] (96) = Chronos median forecast for every day i ≥ FIRST_DAY. Computed year by year and cached."""
    days = F["days"]; B = np.full(F["Y"].shape, np.nan)
    for year in sorted(set(days.year[FIRST_DAY:])):
        idx = [i for i in range(FIRST_DAY, len(days)) if days[i].year == year]
        cached = chronos11.CACHE / f"{model}_{year}_{CTX}d_{COVSET}.npz"
        if cached.exists():
            t = np.load(cached, allow_pickle=True)["t"].item()
        else:                                    # 11's table() writes {model}_{ctx}d_{cov}.npz → rename per year
            t0 = time.time()
            t = chronos11.table(F, model, CTX, COVSET, [days[i] for i in idx])
            (chronos11.CACHE / f"{model}_{CTX}d_{COVSET}.npz").rename(cached)
            print(f"  base {model} {year}: {len(idx)} days in {time.time() - t0:.0f}s", flush=True)
        for i in idx: B[i] = t[days[i]]
    return B


def make_model(F: dict, B: np.ndarray, kind: str, alpha: float):
    """Forecaster ŷ_D = B_D + f(x_D), refit every REFIT_EVERY days on residuals of days ≤ D−2."""
    days = F["days"]; Y = F["Y"].values
    R = Y - B
    R2 = np.vstack([np.full((2, 96), np.nan), R[:-2]])           # R_{D−2}: known at the deadline
    blocks = [F["calendar"].values, F["weather"].values, F["daylight"].values]
    if kind in ("mlp", "mlp+R"): blocks.append(B)
    if kind == "mlp+R": blocks.append(R2)
    X = np.hstack(blocks); state = {}

    def fit(last_train):
        m = ((days <= last_train) & (np.arange(len(days)) >= FIRST_DAY)
             & np.isfinite(X).all(1) & np.isfinite(R).all(1))
        mu, sd = X[m].mean(0), X[m].std(0) + 1e-6
        tm, ts = R[m].mean(0), R[m].std(0) + 1e-6
        Z, T = (X[m] - mu) / sd, (R[m] - tm) / ts
        if kind == "ridge":
            nets = [Ridge(alpha=alpha).fit(Z, T)]
        else:
            nets = [MLPRegressor(hidden_layer_sizes=HIDDEN, alpha=alpha, max_iter=300, random_state=s,
                                 learning_rate_init=1e-3).fit(Z, T) for s in range(SEEDS)]
        return nets, mu, sd, tm, ts

    def forecast(history, D):
        Dt = pd.Timestamp(D); i = days.get_loc(Dt)
        if kind == "none":
            return B[i]
        if "fit_D" not in state or (Dt - state["fit_D"]).days >= REFIT_EVERY:
            state["model"], state["fit_D"] = fit(Dt - pd.Timedelta(days=2)), Dt
        nets, mu, sd, tm, ts = state["model"]
        z = (X[i] - mu) / sd
        return B[i] + np.mean([n.predict(z[None])[0] for n in nets], axis=0) * ts + tm
    return forecast


if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else "chronos-3-small"
    do_test = "test" in sys.argv[3:]
    name = ("" if model == "chronos-3-small" else "dev_") + model + ("" if COVSET == "full" else f"_{COVSET}")
    out = HERE if name == "chronos-3-small" else HERE / name
    out.mkdir(exist_ok=True)
    F, Yd = protocol.load_features()
    B = base_table(F, model)
    print(f"base table: {np.isfinite(B).all(1).sum()} days", flush=True)

    rows = []
    for kind, alpha in [("none", 0), ("ridge", 1), ("ridge", 10), ("ridge", 100),
                        ("mlp", 1e-2), ("mlp", 1.0), ("mlp+R", 1e-2), ("mlp+R", 1.0)]:
        t0 = time.time()
        v, per = protocol.val_long(lambda: make_model(F, B, kind, alpha), Yd)
        rows.append({"kind": kind, "alpha": alpha, "val_long": v, **per})
        print({k: (round(x) if isinstance(x, float) and x > 10 else x) for k, x in rows[-1].items()},
              f"{time.time() - t0:.0f}s", flush=True)
    G = pd.DataFrame(rows).sort_values("val_long"); G.to_csv(out / "grid_validation.csv", index=False)
    print("\nvalidation grid:\n", G.round(0).to_string(index=False), flush=True)

    b = G[G.kind != "none"].iloc[0]
    pd.Series({"base": model, "covset": COVSET, **b.to_dict()}).to_csv(out / "chosen.csv")
    if not do_test:
        sys.exit(0)
    run(make_model(F, B, "none", 0), f"13a {model} base only (91d, cov={COVSET})", out / "13a_base_only",
        Y=Yd, test_days=protocol.TEST)
    run(make_model(F, B, b.kind, float(b.alpha)), f"13 {model} cov={COVSET} + {b.kind} correction (α={b.alpha:g})",
        out, Y=Yd, test_days=protocol.TEST)
