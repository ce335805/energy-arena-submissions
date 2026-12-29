"""
Solar 05 — Chronos-3-small zero-shot, the load winner's recipe adapted to solar:

    target       hourly capacity factor cf_h = Y_h / cap  (removes the capacity trend; Chronos scales per window anyway)
    context      up to 728 days (limited by the weather archive start 2024-02-01), ends at D−2 24:00
    covariates   past AND future: forecast GHI (PV-weighted) and clear-sky GHI (deterministic)  — hourly
    horizon      48 h (D−1, D) → mean-preserving spline → 96 quarter-hours of D, × cap(D), night = 0

Runs on the Apple GPU (MPS, float32 patch from load/11). The base table (one forecast per day since 2024-03,
also used by 06 as training data) is cached in cache/. Diagnostic variant "history only" (no covariates) is
run on the val/test days only.
"""
import importlib.util, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import common as C

HERE = Path(__file__).parent
CACHE = HERE / "cache"
CTX, MODEL, MIN_CTX = 728, "chronos-3-small", 28
_s = importlib.util.spec_from_file_location("chronos11", C.MODELS / "load" / "11_chronos" / "model.py")
chronos11 = importlib.util.module_from_spec(_s); _s.loader.exec_module(chronos11)


def series(F):
    cf = (F["Y"].values / F["cap"].values[:, None])
    y = pd.Series(C.hourly(cf).reshape(-1)).interpolate(limit_direction="both").values.astype(np.float32)
    cov = {k: C.hourly(F[k].values).reshape(-1).astype(np.float32) for k in ["ghi", "cs"]}
    return y, cov


def base_days(F):
    ok = C.weather_ok(F); first = int(np.argmax(ok))
    return [i for i in range(first + MIN_CTX + 1, len(ok)) if ok[i] and ok[i - 1]], first


def base_table(F, covs=True, days_idx=None) -> tuple[dict, float]:
    """{day index i: 48 hourly cf medians for D−1, D}. Cached; returns (table, seconds per day computed)."""
    CACHE.mkdir(exist_ok=True); tag = "ghi_cs" if covs else "none"
    path = CACHE / f"{MODEL}_{CTX}d_{tag}.npz"
    have = dict(np.load(path, allow_pickle=True)["t"].item()) if path.exists() else {}
    idx, first = base_days(F)
    todo = [i for i in (days_idx or idx) if i not in have]; spd = float("nan")
    if todo:
        y, cov = series(F); pipe = chronos11.pipeline(MODEL); t0 = time.time()
        print(f"  Chronos on {chronos11.DEVICE}: {len(todo)} days", flush=True)
        for s in range(0, len(todo), 128):
            chunk, inputs = todo[s: s + 128], []
            for i in chunk:
                end = 24 * (i - 1); n = min(CTX * 24, end - 24 * first)
                item = {"target": y[end - n: end]}
                if covs:
                    item["past_covariates"] = {k: v[end - n: end] for k, v in cov.items()}
                    item["future_covariates"] = {k: v[end: end + 48] for k, v in cov.items()}
                inputs.append(item)
            _, mean = pipe.predict_quantiles(inputs, prediction_length=48, quantile_levels=[0.5],
                                             cross_learning=False, batch_size=32)
            have.update({i: m[0].float().cpu().numpy() for i, m in zip(chunk, mean)})
            np.savez(path, t=np.array(have, dtype=object))
            spd = (time.time() - t0) / (s + len(chunk))
            print(f"  base {tag}: {s + len(chunk)}/{len(todo)}  {spd:.2f} s/day", flush=True)
    return have, spd


def base_matrix(F, table) -> np.ndarray:
    """Quarter-hour base forecast in MW (NaN where no base)."""
    B = np.full(F["Y"].shape, np.nan); idx = sorted(table)
    q = C.upsample(np.stack([table[i] for i in idx]))
    B[idx] = np.clip(q, 0, None) * F["cap"].values[idx, None]
    return np.where(C.night(F), 0.0, B)


def make(F, B):
    days = F["days"]
    return lambda: (lambda D: B[days.get_loc(D)])


def eval_idx(F):
    return [F["days"].get_loc(D) for s in C.SETS for D in C.set_days(s)]


if __name__ == "__main__":
    t0 = time.time(); F = C.build()
    T, spd = base_table(F); base_s = time.time() - t0
    T0, spd0 = base_table(F, covs=False, days_idx=eval_idx(F))
    B0 = base_matrix(F, T0)
    C.final("05a Chronos history only (no weather) — diagnostic", make(F, B0), F, HERE / "history_only", n_jobs=1)
    C.final(f"05 Chronos-3-small zero-shot, hourly cf, {CTX} d, cov GHI + clear-sky", make(F, base_matrix(F, T)), F, HERE,
            n_jobs=1, extra={"base_days": len(T), "base_s_per_day": round(spd, 3) if np.isfinite(spd) else "cached",
                             "base_total_s": round(base_s, 1), "device": chronos11.DEVICE or "cached"})
