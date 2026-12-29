"""
04 — Chronos-3 zero-shot with covariates (no training on our data; the load/wind recipe adapted to prices).

    target       day-ahead price, hourly means (res=1h, upsampled by a mean-preserving spline that starts from the
                 known D−1 hours) or native quarter-hours (res=15m)
    context      the last C days up to the end of D−1 (all known at the 12:00 D−1 deadline)
    horizon      day D (24 or 96 steps)
    covariates   'none'  : price history only (diagnostic)
                 'fund'  : load, solar, wind, residual-load forecasts (past + future)          ← what 02/03 have
                 'all'   : fund + gas, CO₂, outages DE, outages FR (past + future), weekend/holiday flags (future),
                           neighbour prices FR NL BE AT CH CZ PL DK1 NO2 (PAST ONLY: D's neighbour prices are unknown)
Point forecast = Chronos mean (optimal for RMSE). Grid on validation; the chosen config's walk-forward table over
all days is cached for 05.  ⚠ cross_learning=False (otherwise later days' contexts leak into earlier forecasts).
"""
import importlib.util, itertools, time
import numpy as np, pandas as pd
import common as C

_s = importlib.util.spec_from_file_location("chronos11", C.MODELS / "load" / "11_chronos" / "model.py")
chronos11 = importlib.util.module_from_spec(_s); _s.loader.exec_module(chronos11)
CACHE = C.PRICE / "04_chronos" / "cache"
FUND = ["load", "solar", "wind", "rl"]
FUT_EXT = ["gas_ttf", "co2", "out_de", "out_fr"]


def _fill(M):
    return pd.Series(np.asarray(M, float).reshape(-1)).interpolate(limit_direction="both").values.astype(np.float32)


def series(F, res, covset):
    """Flat target + covariate arrays at resolution res; returns (y, fut, past, steps per day)."""
    k = 24 if res == "1h" else 96; agg = (lambda M: C.hourly(np.asarray(M, float))) if res == "1h" else (lambda M: np.asarray(M, float))
    y = _fill(agg(F["Y"].values)); n = len(F["days"])
    fut, past = {}, {}
    if covset in ("fund", "all"):
        fut = {c: _fill(agg(F[c].values)) for c in FUND}
    if covset == "all":
        for c in FUT_EXT:
            v = F[c]; v = v.values if v.ndim == 2 else np.broadcast_to(v.values[:, None], (n, 96))
            fut[c] = _fill(agg(v))
        cal = F["cal"]; we = ((cal.dow5 + cal.dow6) > 0).astype(float).values
        fut["weekend"] = np.repeat(we, k).astype(np.float32); fut["holiday"] = np.repeat(cal.pub.values, k).astype(np.float32)
        past = {f"nb_{z}": _fill(agg(F[f"nb_{z}"].values)) for z in C.NB}
    return y, fut, past, k


def table(F, model, res, ctx, covset, days_idx):
    CACHE.mkdir(parents=True, exist_ok=True); path = CACHE / f"{model}_{res}_{ctx}d_{covset}{C.SFX}.npz"
    have = dict(np.load(path, allow_pickle=True)["t"].item()) if path.exists() else {}
    todo = [i for i in days_idx if i not in have]
    if todo:
        y, fut, past, k = series(F, res, covset); pipe = chronos11.pipeline(model); t0 = time.time()
        for s in range(0, len(todo), 64):
            chunk, inputs = todo[s: s + 64], []
            for i in chunk:
                end = k * i; n = min(ctx * k, end); item = {"target": y[end - n: end]}
                if fut or past:
                    item["past_covariates"] = {**{c: v[end - n: end] for c, v in fut.items()}, **{c: v[end - n: end] for c, v in past.items()}}
                    item["future_covariates"] = {c: v[end: end + k] for c, v in fut.items()}
                inputs.append(item)
            _, mean = pipe.predict_quantiles(inputs, prediction_length=k, quantile_levels=[0.5], cross_learning=False, batch_size=16)
            have.update({i: m[0].float().cpu().numpy() for i, m in zip(chunk, mean)})
            np.savez(path, t=np.array(have, dtype=object))
            print(f"  {path.stem}: {s + len(chunk)}/{len(todo)}  {(time.time() - t0) / (s + len(chunk)):.2f} s/day", flush=True)
    return have


def base_matrix(F, T, res):
    B = np.full(F["Y"].shape, np.nan); idx = sorted(T); V = np.stack([T[i] for i in idx])
    if res == "1h":
        prev = C.hourly(F["Y"].values[np.array(idx) - 1]); V = C.upsample(np.concatenate([prev, V], 1))
    B[idx] = V; return B


def eval_idx(F):
    return [F["days"].get_loc(D) for s in C.SETS for D in C.set_days(s)]


def make(F, B):
    days = F["days"]; return lambda: (lambda D: B[days.get_loc(D)])


GRID = [("1h", 364, "none"), ("1h", 364, "fund"), ("1h", 364, "all"), ("1h", 728, "all"), ("15m", 56, "all"), ("15m", 91, "all")]
MODEL = "chronos-3-small"


def chosen():
    import json
    return json.loads((C.PRICE / "04_chronos" / "summary.json").read_text())["config"]


def main(out):
    F = C.build(ext=True); ev = eval_idx(F); grid = {}
    grid_ = GRID if not C.SFX else [tuple(chosen()[k] for k in ("res", "ctx", "covset"))]   # variant: chosen config only
    for res, ctx, cs in grid_:
        T = table(F, MODEL, res, ctx, cs, ev); key = f"{res} ctx={ctx}d cov={cs}"
        grid[key] = C.val_score(make(F, base_matrix(F, T, res)), F, n_jobs=1)["val_long"]; print(f"{key}: val_long {grid[key]:.2f}", flush=True)
    best = min((g for g in grid_ if g[2] != "none"), key=lambda g: grid[f"{g[0]} ctx={g[1]}d cov={g[2]}"])
    res, ctx, cs = best                       # 'none' = diagnostic only; final = best covariate config
    T = table(F, MODEL, res, ctx, cs, list(range(60, len(F["days"]))))   # walk-forward over all days (for 05)
    C.final(f"04 Chronos-3-small zero-shot ({res}, {ctx} d, cov={cs})", make(F, base_matrix(F, T, res)), F, out, n_jobs=1,
            extra={"config": {"res": res, "ctx": ctx, "covset": cs, "model": MODEL}, "grid": grid, "device": chronos11.DEVICE})
