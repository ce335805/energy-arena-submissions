"""
Model 15 — Chronos-3 on HOURLY data with a full-year context, upsampled back to 15 min (+ learned correction).

Idea: Chronos sees a fixed budget of time steps. Hourly means (4× coarser) let the same budget cover a whole
year, so the context contains last year's Christmas, summer, … Then go back to 15 min:

    15-min load, hdd, holiday ──hourly mean──▶ hourly series (24/day)
    Chronos-3-small, context = last CTX_H days (hourly), horizon 48 h (D−1, D) → B_h ∈ ℝ⁴⁸
    U: mean-preserving upsampling ℝ⁴⁸ → ℝ¹⁹² (spline through the CUMULATIVE load, differenced at quarter edges,
       so the 4 quarters of every hour average exactly to the hourly value); keep day D (last 96)
    15a  ŷ = U·B_h                           (no learning)
    15   ŷ = U·B_h + f_θ(x_D)                (model-13 correction: MLP/ridge on walk-forward residuals,
                                              learns intra-hour shape AND systematic misses in one go)

Checks / controls (all evaluated on the same 4 validation blocks + test):
    oracle   U applied to the TRUE hourly means → best possible error of the hourly route (no forecasting)
    15a'     hourly base with only 91 d context  → effect of resolution alone, same days as 13a
    15c      Chronos at 15 min with 341 d context (its max is 32,768 steps) → is downsampling needed at all?

Usage:  python model.py [MODEL]      MODEL = chronos-3-small (default) | chronos-3-tiny (dev)
Covariates: hdd + holiday (the 13 pick). Weather = actual temperature ("oracle"), as in 03–14.
"""
from __future__ import annotations
import importlib.util, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))           # research/ (for shared/)
from shared import protocol, sequence as sq     # noqa: E402
from shared.backtest import run                 # noqa: E402

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
CACHE = HERE / "cache"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "chronos-3-small"
OUT = HERE if MODEL == "chronos-3-small" else HERE / f"dev_{MODEL}"
KEYS = ["hdd", "holiday"]
CTX_H = 364                                     # hourly context in days (8,736 steps)

# reuse 11 (pipeline on MPS + float32 patch, 15-min table) and 13 (correction) — 13 reads sys.argv at import
_argv = sys.argv; sys.argv = ["13", MODEL, "hdd_hol"]
def _load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m); return m
chronos11 = _load("chronos11", ROOT / "11_chronos" / "model.py")
m13 = _load("m13", ROOT / "13_chronos_residual" / "model.py")
sys.argv = _argv
chronos11.COVSETS["hdd_hol"] = KEYS
chronos11.CACHE = CACHE                         # 15c cache lives here, not in 11/13


# ── hourly series ────────────────────────────────────────────────────────────────────────────────────────
def hourly(F: dict) -> tuple[np.ndarray, dict]:
    y = sq.flat(F["Y"]).reshape(-1, 4).mean(1)
    cov = {k: v.reshape(-1, 4).mean(1) for k, v in sq.covariates(F).items() if k in KEYS}
    return y.astype(np.float32), {k: v.astype(np.float32) for k, v in cov.items()}


def upsample(h: np.ndarray, kind: str = "spline") -> np.ndarray:
    """(…, 48) hourly means → (…, 192) quarter-hour values whose 4-quarter means equal the hourly means.
    spline: cubic spline through the cumulative sum C(t) at the 49 hour edges, quarter mean = ΔC / 0.25 h.
    step:   repeat each hourly value 4×."""
    if kind == "step":
        return np.repeat(h, 4, axis=-1)
    C = np.concatenate([np.zeros(h.shape[:-1] + (1,)), np.cumsum(h, -1)], -1)
    cs = CubicSpline(np.arange(h.shape[-1] + 1), C, axis=-1, bc_type="not-a-knot")
    return np.diff(cs(np.arange(0, h.shape[-1] + 1e-9, 0.25)), axis=-1) * 4


def hourly_table(F: dict, ctx_days: int, days_idx, tag: str) -> dict:
    """{day index: 48 hourly medians (D−1, D)}, cached per tag; context = min(ctx_days, available) days."""
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{MODEL}_h{ctx_days}d_{tag}.npz"
    have = dict(np.load(path, allow_pickle=True)["t"].item()) if path.exists() else {}
    todo = [i for i in days_idx if i not in have]
    if todo:
        y, cov = hourly(F); pipe = chronos11.pipeline(MODEL); t0 = time.time()
        for s in range(0, len(todo), 256):                    # chunks → resumable cache
            chunk, inputs = todo[s: s + 256], []
            for i in chunk:
                end = 24 * (i - 1); n = min(ctx_days * 24, end)
                inputs.append({"target": y[end - n: end],
                               "past_covariates": {k: cov[k][end - n: end] for k in KEYS},
                               "future_covariates": {k: cov[k][end: end + 48] for k in KEYS}})
            _, mean = pipe.predict_quantiles(inputs, prediction_length=48, quantile_levels=[0.5],
                                             cross_learning=False, batch_size=32)
            have.update({i: m[0].float().cpu().numpy() for i, m in zip(chunk, mean)})
            np.savez(path, t=np.array(have, dtype=object))
            print(f"  hourly base ({ctx_days} d): {s + len(chunk)}/{len(todo)}  "
                  f"{(time.time() - t0) / (s + len(chunk)):.2f} s/day", flush=True)
    return have


def base_matrix(F: dict, table: dict, kind: str = "spline") -> np.ndarray:
    """B[i] (96) = upsampled hourly forecast for day i (NaN where not computed)."""
    B = np.full(F["Y"].shape, np.nan)
    idx = sorted(table); H = np.stack([table[i] for i in idx])
    B[idx] = upsample(H, kind)[:, 96:]
    return B


def from_matrix(B: np.ndarray, F: dict):
    days = F["days"]
    return lambda history, D: B[days.get_loc(pd.Timestamp(D))]


def score_block(B, F, Yd):
    v, per = protocol.val_long(lambda: from_matrix(B, F), Yd)
    return {"val_long": v, **per}


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    F, Yd = protocol.load_features(); days = F["days"]
    val_days = [d for d0 in protocol.BLOCKS.values() for d in protocol.block_days(d0)]
    eval_idx = [days.get_loc(pd.Timestamp(d)) for d in val_days + list(protocol.TEST)]
    test = lambda B: protocol.score(lambda: from_matrix(B, F), Yd, protocol.TEST)
    rows = []

    # 0 ── oracle: true hourly means of D−1, D → upsample → compare with true 15-min load
    y_h, _ = hourly(F); Yh = y_h.reshape(-1, 24)
    for kind in ["step", "spline"]:
        Bo = np.full(F["Y"].shape, np.nan); H2 = np.hstack([Yh[1:-1], Yh[2:]])
        ok = np.isfinite(H2).all(1); r = np.where(ok)[0] + 2
        Bo[r] = upsample(H2[ok], kind)[:, 96:]
        err = (Bo[93:] - F["Y"].values[93:]).ravel()
        rows.append({"variant": f"oracle true-hourly + {kind}", **score_block(Bo, F, Yd), "test": test(Bo),
                     "all_days_2019+": float(np.sqrt(np.nanmean(err ** 2)))})
        print(rows[-1], flush=True)

    # 1 ── controls on validation + test only (cheap)
    t0 = time.time(); T91 = hourly_table(F, 91, eval_idx, "hdd_hol")
    rows.append({"variant": "15a' hourly 91 d + spline", **score_block(base_matrix(F, T91), F, Yd),
                 "test": test(base_matrix(F, T91)), "secs": time.time() - t0}); print(rows[-1], flush=True)

    t0 = time.time(); t15 = chronos11.table(F, MODEL, 341, "hdd_hol", val_days + list(protocol.TEST))
    Bc = np.full(F["Y"].shape, np.nan)
    for d, v in t15.items(): Bc[days.get_loc(pd.Timestamp(d))] = v
    rows.append({"variant": "15c 15-min 341 d (no downsampling)", **score_block(Bc, F, Yd), "test": test(Bc),
                 "secs": time.time() - t0}); print(rows[-1], flush=True)

    # 2 ── full-year hourly base for every day since 2019 (training data for the correction)
    t0 = time.time(); T = hourly_table(F, CTX_H, list(range(m13.FIRST_DAY, len(days))), "hdd_hol")
    for kind in ["step", "spline"]:
        B = base_matrix(F, T, kind)
        rows.append({"variant": f"15a hourly {CTX_H} d + {kind}", **score_block(B, F, Yd), "test": test(B),
                     "secs": time.time() - t0}); print(rows[-1], flush=True)
    B = base_matrix(F, T, "spline")

    # 3 ── correction on top (13's grid; selection on validation only)
    grid = []
    for kind, alpha in [("ridge", 10), ("ridge", 100), ("mlp", 1e-2), ("mlp", 1.0), ("mlp+R", 1e-2), ("mlp+R", 1.0)]:
        t0 = time.time()
        v, per = protocol.val_long(lambda: m13.make_model(F, B, kind, alpha), Yd)
        grid.append({"kind": kind, "alpha": alpha, "val_long": v, **per})
        print({k: (round(x) if isinstance(x, float) and x > 10 else x) for k, x in grid[-1].items()},
              f"{time.time() - t0:.0f}s", flush=True)
    G = pd.DataFrame(grid).sort_values("val_long"); G.to_csv(OUT / "grid_validation.csv", index=False)
    b = G.iloc[0]
    pd.Series({"base": MODEL, "ctx_hourly_days": CTX_H, **b.to_dict()}).to_csv(OUT / "chosen.csv")

    R = pd.DataFrame(rows); R.to_csv(OUT / "variants.csv", index=False)
    print("\nvariants:\n", R.round(0).to_string(index=False))
    print("\ncorrection grid:\n", G.round(0).to_string(index=False), flush=True)

    run(from_matrix(B, F), f"15a {MODEL} hourly {CTX_H} d + spline upsampling (base only)",
        OUT / "15a_base_only", Y=Yd, test_days=protocol.TEST)
    run(m13.make_model(F, B, b.kind, float(b.alpha)),
        f"15 {MODEL} hourly {CTX_H} d + spline + {b.kind} correction (α={b.alpha:g})", OUT, Y=Yd, test_days=protocol.TEST)
