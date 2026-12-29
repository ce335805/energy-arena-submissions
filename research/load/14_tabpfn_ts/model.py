"""
Model 14 — TabPFN-TS zero-shot with TabPFN-4 (Prior Labs, via their cloud API).

Forecasting as TABULAR regression: every quarter-hour is a row
    [running index, calendar features (hour, weekday, …), sin/cos seasonal features, hdd, holiday]  →  load
The context rows (target known) and the future rows (target unknown) are given to a pretrained transformer,
which predicts the unknown targets in a single forward pass. No training on our data (zero-shot), same as 11.

Protocol identical to 11 / 13a, so they are directly comparable:
    context  = last 91 days up to the end of D−2  (load + hdd + holiday)
    future   = 192 quarter-hours of hdd + holiday (D−1 and D), score the last 96 (day D)
One API request per target day → forecasts cannot share information across days (no leakage).
Nothing is tuned, so validation and test are both just evaluated.

VARIANT "seasonal" (python model.py seasonal): instead of one contiguous 91-day window the context is
    last 60 days  +  the same calendar date ±14 days in every earlier year with data (2018-10 → up to 8 years)
    ≈ 60 + 8×29 days ≈ 28k rows. So the model sees how this season (e.g. Christmas) behaved in past years.
TabPFN ignores row order, so gaps are fine, but three default features are row-based and break across gaps
(running_index = row counter, auto-seasonal FFT, covariate lags). This variant keeps only the timestamp-based
CalendarFeature and adds t_days = real time in days as a known covariate (for the level trend over years).

Requires TABPFN_TOKEN in energy-arena-participate/.env. Data is sent to Prior Labs' servers.
The library pins v3.5 by default; we request v4 explicitly ("v4_default").
Weights license: research / evaluation only, no commercial use.
Weather = actual temperature ("oracle"), as in 03–13.
"""
from __future__ import annotations
import os, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd

os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
from dotenv import load_dotenv                                    # noqa: E402
load_dotenv(Path(__file__).resolve().parents[3] / "energy-arena-participate" / ".env")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared import protocol, sequence as sq       # noqa: E402
from shared.backtest import run                  # noqa: E402

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
CACHE = HERE / "cache"
KEYS, VERSION = ["hdd", "holiday"], "v4_default"
VARIANT = sys.argv[1] if len(sys.argv) > 1 else "base"
assert VARIANT in ("base", "seasonal"), VARIANT
CTX = 91 if VARIANT == "base" else 60        # contiguous recent days
PAST_PM = 14                                 # seasonal variant: ± days around the same date in earlier years
OUT = HERE if VARIANT == "base" else HERE / f"seasonal_{CTX}d_pm{PAST_PM}"


def context_slots(F: dict, i: int, end: int) -> np.ndarray:
    """Quarter-hour indices of the context rows for target day index i (all < end, i.e. ≤ end of D−2)."""
    recent = np.arange(end - CTX * 96, end)
    if VARIANT == "base": return recent
    days, D, parts = F["days"], F["days"][i], []
    for k in range(1, 20):
        c = D - pd.DateOffset(years=k)
        lo, hi = c - pd.Timedelta(days=PAST_PM), c + pd.Timedelta(days=PAST_PM)
        if lo < days[0]: break
        j0, j1 = days.get_loc(lo), days.get_loc(hi)
        parts.append(np.arange(j0 * 96, (j1 + 1) * 96))
    idx = np.concatenate(parts[::-1] + [recent])
    assert idx.max() < end and np.all(np.diff(idx) > 0)
    return idx


def table(F: dict, days) -> dict:
    """{day: 96-vector} median forecasts; cached on disk after every request (API calls are slow / can fail)."""
    from tabpfn_time_series import TabPFNTSPipeline, TabPFNMode
    from tabpfn_time_series.features import CalendarFeature
    CACHE.mkdir(exist_ok=True)
    tag = f"{CTX}d" if VARIANT == "base" else f"{CTX}d_pm{PAST_PM}y"
    path = CACHE / f"{VERSION}_{tag}_{'_'.join(KEYS)}.npz"
    have = dict(np.load(path, allow_pickle=True)["t"].item()) if path.exists() else {}
    todo = [d for d in days if d not in have]
    if not todo: return have
    extra = {} if VARIANT == "base" else {"temporal_features": [CalendarFeature()]}
    pipe = TabPFNTSPipeline(tabpfn_mode=TabPFNMode.CLIENT, max_context_length=32768,
                            tabpfn_model_config={"model_path": VERSION}, **extra)
    y = sq.flat(F["Y"]).astype(np.float32); ts = sq.timestamps(F)
    cov = {k: np.asarray(v, dtype=np.float32) for k, v in sq.covariates(F).items()}
    keys = list(KEYS)
    if VARIANT == "seasonal":
        cov["t_days"] = ((ts - pd.Timestamp("2000-01-01")) / pd.Timedelta(days=1)).to_numpy(np.float32)
        keys.append("t_days")
    t0 = time.time()
    for j, d in enumerate(todo, 1):
        i = F["days"].get_loc(pd.Timestamp(d)); end, hend = sq.cut(i)
        c = context_slots(F, i, end)
        ctx = pd.DataFrame({"timestamp": ts[c], "target": y[c], **{k: cov[k][c] for k in keys}})
        fut = pd.DataFrame({"timestamp": ts[end: hend], **{k: cov[k][end: hend] for k in keys}})
        p = pipe.predict_df(ctx, future_df=fut, quantiles=[0.5])
        have[d] = p["target"].to_numpy()[-96:].astype(np.float32)
        np.savez(path, t=np.array(have, dtype=object))
        print(f"  {j}/{len(todo)}  {d}  {len(c)} rows  {(time.time() - t0) / j:.1f} s/req", flush=True)
    return have


def make(F: dict, days):
    t = table(F, days)
    return lambda history, D: t[D]


if __name__ == "__main__":
    F, Yd = protocol.load_features()
    val_days = [d for d0 in protocol.BLOCKS.values() for d in protocol.block_days(d0)]
    table(F, val_days + list(protocol.TEST))
    v, per = protocol.val_long(lambda: make(F, val_days), Yd)
    print("\nvalidation:", {"val_long": round(v), **{k: round(x) for k, x in per.items()}})
    OUT.mkdir(exist_ok=True)
    pd.Series({"model": "TabPFN-4 (client)", "version": VERSION, "variant": VARIANT, "ctx_days": CTX,
               "past_years_pm_days": PAST_PM if VARIANT == "seasonal" else None, "covariates": "+".join(KEYS),
               "val_long": v, **per}).to_csv(OUT / "validation.csv")
    ctx_txt = f"{CTX} d context" if VARIANT == "base" else f"{CTX} d + same date ±{PAST_PM} d of past years"
    run(make(F, protocol.TEST), f"14{'' if VARIANT == 'base' else 'b'} TabPFN-4 zero-shot (client, {ctx_txt}, HDD+holiday)",
        OUT, Y=Yd, test_days=protocol.TEST)
