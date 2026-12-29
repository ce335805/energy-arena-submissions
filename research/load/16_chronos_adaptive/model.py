"""
Model 16 — Chronos-3 on an ADAPTIVE (non-uniform but fixed) time grid, long context, spline back to 15 min + MLP.

Generalises 15 (hourly = 24 equal bins of 4 quarter-hours). A grid is a set of bin edges in quarter-hours
    0 = e₀ < e₁ < … < e_k = 96          (the SAME every day → Chronos sees k steps/day, period k, warped clock)
Each day's load / hdd / holiday is averaged per bin → a regular series of k steps/day for Chronos.
Upsampling U_e: cubic spline through the CUMULATIVE load at the (non-uniform) bin edges, differenced at
quarter edges → mean-preserving (each bin's quarters average exactly to the bin value).

Choosing the grid (step 2, "rd"): optimal segmentation of the day,
    min_e  Σ_d ‖ y_d − U_e(bin means of y_{d−1}, y_d) ‖²        (oracle reconstruction error)
solved per k by greedy merging (start from 96 bins, repeatedly remove the edge that hurts least) followed by
local edge moves. Only days BEFORE the first validation block are used → validation/test stay untouched.
Rule for the final grid: smallest k whose optimised oracle error ≤ that of uniform hourly (k = 24).

Usage:
    python model.py check                  generic code, grid u24 + 364 d, must reproduce 15a on val+test days
    python model.py rd                     step 2: rate–distortion curve → grids.json, rd.csv, rd.png
    python model.py run GRID CTX [MODEL]   base table for all days since 2019 + 13's correction grid + test
                                           GRID = u24 (uniform hourly) | a<k> (optimised, from grids.json)
Covariates hdd + holiday. Weather = actual temperature ("oracle"), as in 03–15.
"""
from __future__ import annotations
import importlib.util, json, sys, time, warnings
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
KEYS = ["hdd", "holiday"]
GRIDS = HERE / "grids.json"

_argv = sys.argv; sys.argv = ["13", "chronos-3-small", "hdd_hol"]     # 13 parses argv at import
def _load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m); return m
chronos11 = _load("chronos11", ROOT / "11_chronos" / "model.py")
m13 = _load("m13", ROOT / "13_chronos_residual" / "model.py")
sys.argv = _argv


# ── grids ────────────────────────────────────────────────────────────────────────────────────────────────
def uniform(k: int) -> np.ndarray:
    return np.linspace(0, 96, k + 1).round().astype(int)


def get_grid(name: str) -> np.ndarray:
    if name.startswith("u"): return uniform(int(name[1:]))
    return np.array(json.loads(GRIDS.read_text())[name])


def binned(M: np.ndarray, e: np.ndarray) -> np.ndarray:
    """(days, 96) → (days, k) bin means."""
    return np.stack([M[:, a:b].mean(1) for a, b in zip(e[:-1], e[1:])], 1)


def upsample(v: np.ndarray, e: np.ndarray) -> np.ndarray:
    """(n, 2k) bin means for D−1, D on grid e → (n, 96) quarter-hour values of day D (mean-preserving)."""
    w = np.diff(e); w2 = np.concatenate([w, w])
    X = np.concatenate([[0], np.cumsum(w2)])                                   # edges in quarter-hours
    C = np.concatenate([np.zeros((len(v), 1)), np.cumsum(v * w2, 1)], 1)        # cumulative load
    q = np.diff(CubicSpline(X, C, axis=1, bc_type="not-a-knot")(np.arange(193)), axis=1)
    return q[:, 96:]


def oracle_rmse(Y: np.ndarray, e: np.ndarray) -> float:
    """Reconstruct day D from the TRUE bin means of D−1, D; RMSE over all rows of Y (consecutive days)."""
    b = binned(Y, e); v = np.hstack([b[:-1], b[1:]])
    return float(np.sqrt(np.mean((upsample(v, e) - Y[1:]) ** 2)))


def optimise(Y: np.ndarray, ks: list[int]) -> dict[int, list[int]]:
    """Greedy merging from 96 bins down to min(ks), then local edge moves at each k in ks."""
    e = list(range(97)); out = {}
    while len(e) - 1 > min(ks):
        errs = [oracle_rmse(Y, np.array(e[:j] + e[j + 1:])) for j in range(1, len(e) - 1)]
        del e[1 + int(np.argmin(errs))]
        k = len(e) - 1
        if k in ks:
            out[k] = refine(Y, e[:]); print(f"  k={k:2d}  oracle {oracle_rmse(Y, np.array(out[k])):.0f} MW", flush=True)
    return out


def refine(Y: np.ndarray, e: list[int], steps=(-2, -1, 1, 2)) -> list[int]:
    best = oracle_rmse(Y, np.array(e)); improved = True
    while improved:
        improved = False
        for j in range(1, len(e) - 1):
            for s in steps:
                c = e[:]; c[j] += s
                if not (c[j - 1] < c[j] < c[j + 1]): continue
                r = oracle_rmse(Y, np.array(c))
                if r < best - 1e-6: best, e, improved = r, c, True
    return e


# ── Chronos on a grid ────────────────────────────────────────────────────────────────────────────────────
def series(F: dict, e: np.ndarray) -> tuple[np.ndarray, dict]:
    cov = sq.covariates(F)
    y = binned(F["Y"].values, e).reshape(-1).astype(np.float32)
    c = {k: binned(cov[k].reshape(-1, 96), e).reshape(-1).astype(np.float32) for k in KEYS}
    return y, c


def base_table(F: dict, grid: str, ctx_days: int, days_idx, model: str) -> dict:
    """{day index: 2k bin medians (D−1, D)}; context = min(ctx_days, available) days. Cached, resumable."""
    e = get_grid(grid); k = len(e) - 1
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{model}_{grid}_{ctx_days}d.npz"
    have = dict(np.load(path, allow_pickle=True)["t"].item()) if path.exists() else {}
    todo = [i for i in days_idx if i not in have]
    if todo:
        y, cov = series(F, e); pipe = chronos11.pipeline(model); t0 = time.time()
        for s in range(0, len(todo), 256):
            chunk, inputs = todo[s: s + 256], []
            for i in chunk:
                end = k * (i - 1); n = min(ctx_days * k, end)
                inputs.append({"target": y[end - n: end],
                               "past_covariates": {c: cov[c][end - n: end] for c in KEYS},
                               "future_covariates": {c: cov[c][end: end + 2 * k] for c in KEYS}})
            _, mean = pipe.predict_quantiles(inputs, prediction_length=2 * k, quantile_levels=[0.5],
                                             cross_learning=False, batch_size=32)
            have.update({i: m[0].float().cpu().numpy() for i, m in zip(chunk, mean)})
            np.savez(path, t=np.array(have, dtype=object))
            print(f"  base {grid} {ctx_days} d: {s + len(chunk)}/{len(todo)}  "
                  f"{(time.time() - t0) / (s + len(chunk)):.2f} s/day", flush=True)
    return have


def base_matrix(F: dict, table: dict, grid: str) -> np.ndarray:
    B = np.full(F["Y"].shape, np.nan); idx = sorted(table)
    B[idx] = upsample(np.stack([table[i] for i in idx]), get_grid(grid))
    return B


def from_matrix(B, F):
    days = F["days"]
    return lambda history, D: B[days.get_loc(pd.Timestamp(D))]


def evaluate(B, F, Yd) -> dict:
    v, per = protocol.val_long(lambda: from_matrix(B, F), Yd)
    return {"val_long": v, **per, "test": protocol.score(lambda: from_matrix(B, F), Yd, protocol.TEST)}


def eval_idx(F):
    days = F["days"]
    val = [d for d0 in protocol.BLOCKS.values() for d in protocol.block_days(d0)]
    return [days.get_loc(pd.Timestamp(d)) for d in val + list(protocol.TEST)]


def rd_days(F) -> np.ndarray:
    """Rows used to choose grids: consecutive days from 2019 up to 2 weeks before the first validation block."""
    days = F["days"]; stop = pd.Timestamp(min(protocol.BLOCKS.values())) - pd.Timedelta(days=14)
    Y = F["Y"].values[(days >= "2019-01-01") & (days < stop)]
    return Y[np.isfinite(Y).all(1)]


# ── commands ─────────────────────────────────────────────────────────────────────────────────────────────
def cmd_check(F, Yd):
    idx = eval_idx(F)
    T = base_table(F, "u24", 364, idx, "chronos-3-small")
    t15 = np.load(ROOT / "15_chronos_hourly/cache/chronos-3-small_h364d_hdd_hol.npz", allow_pickle=True)["t"].item()
    d = max(np.abs(T[i] - t15[i]).max() for i in idx)
    B = base_matrix(F, T, "u24"); r = evaluate(B, F, Yd)
    print(f"check: max |Δ| hourly forecasts vs 15 = {d:.3f} MW;  val_long {r['val_long']:.0f} (15a: 2,434)  "
          f"test {r['test']:.0f} (15a: 1,470)")


def cmd_rd(F):
    Y = rd_days(F); ks = [8, 10, 12, 14, 16, 20, 24, 32, 48]
    print(f"rate–distortion on {len(Y)} days (2019 … before validation)", flush=True)
    t0 = time.time(); opt = optimise(Y, ks); print(f"  optimisation {time.time() - t0:.0f} s")
    rows = [{"k": k, "uniform": oracle_rmse(Y, uniform(k)) if 96 % k == 0 else np.nan,
             "optimised": oracle_rmse(Y, np.array(opt[k]))} for k in ks]
    R = pd.DataFrame(rows); R.to_csv(HERE / "rd.csv", index=False); print(R.round(0).to_string(index=False))
    u24 = R.loc[R.k == 24, "uniform"].item()
    k_star = int(R[R.optimised <= u24].k.min())
    GRIDS.write_text(json.dumps({f"a{k}": v for k, v in opt.items()} | {"chosen": f"a{k_star}"}, indent=1))
    print(f"chosen: a{k_star} (smallest k with optimised oracle ≤ uniform hourly {u24:.0f} MW): "
          f"edges (h) {[round(x / 4, 2) for x in opt[k_star]]}")
    plot_rd(R, opt[k_star], k_star, Y)


def plot_rd(R, e, k, Y):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2))
    a.plot(R.k, R.optimised, "o-", color="#2a6fdb", label="optimised grid")
    u = R.dropna(subset=["uniform"]); a.plot(u.k, u.uniform, "s--", color="#999999", label="uniform grid")
    a.axvline(k, color="#d1495b", lw=1); a.set(xlabel="bins per day k", ylabel="oracle RMSE (MW)",
                                                 title="Rate–distortion: steps per day vs reconstruction error")
    a.legend(frameon=False); a.grid(alpha=.3)
    t = np.arange(96) / 4; prof = Y.mean(0)
    b.plot(t, prof / 1000, color="#2a6fdb")
    for x in e: b.axvline(x / 4, color="#d1495b", lw=.8, alpha=.7)
    b.set(xlabel="hour of day", ylabel="mean load (GW)", title=f"Chosen grid a{k}: bin edges (red)")
    b.grid(alpha=.3); fig.tight_layout(); fig.savefig(HERE / "rd.png", dpi=130)


def cmd_run(F, Yd, grid, ctx, model):
    tag = f"{grid}_{ctx}d" + ("" if model == "chronos-3-small" else f"_{model}")
    out = HERE / tag; out.mkdir(exist_ok=True); t0 = time.time()
    T = base_table(F, grid, ctx, list(range(m13.FIRST_DAY, len(F["days"]))), model)
    B = base_matrix(F, T, grid); base = {"variant": f"{tag} base", **evaluate(B, F, Yd), "secs": time.time() - t0}
    print(base, flush=True)
    grid_rows = []
    for kind, alpha in [("ridge", 10), ("mlp", 1e-2), ("mlp", 1.0), ("mlp+R", 1e-2)]:
        v, per = protocol.val_long(lambda: m13.make_model(F, B, kind, alpha), Yd)
        grid_rows.append({"kind": kind, "alpha": alpha, "val_long": v, **per}); print(grid_rows[-1], flush=True)
    G = pd.DataFrame(grid_rows).sort_values("val_long"); G.to_csv(out / "grid_validation.csv", index=False)
    b = G.iloc[0]
    res = run(m13.make_model(F, B, b.kind, float(b.alpha)),
              f"16 {model} grid {grid}, {ctx} d + spline + {b.kind} (α={b.alpha:g})", out, Y=Yd, test_days=protocol.TEST)
    pd.Series({**base, "corr_kind": b.kind, "corr_alpha": b.alpha, "corr_val_long": b.val_long,
               **{f"corr_{k}": b[k] for k in protocol.BLOCKS}}).to_csv(out / "summary.csv")


if __name__ == "__main__":
    F, Yd = protocol.load_features()
    cmd = sys.argv[1]
    if cmd == "check": cmd_check(F, Yd)
    elif cmd == "rd": cmd_rd(F)
    elif cmd == "run":
        grid = sys.argv[2]
        if grid == "chosen": grid = json.loads(GRIDS.read_text())["chosen"]
        cmd_run(F, Yd, grid, int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "chronos-3-small")
