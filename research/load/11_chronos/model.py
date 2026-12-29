"""
Model 11 — Chronos-3, a pretrained time-series foundation model (Amazon, transformer, ~470M / ~120M params).

ZERO-SHOT: no training on our data at all. For target day D the model reads the last C quarter-hours up to
the end of D−2 and outputs quantiles for the next h = 192 steps; we score the median of the last 96 (day D).

    context  y[end−C : end]                     (+ optional covariates over the same window = "past_covariates")
    future   x[end : end+192]                   known-future covariates (HDD, holidays) = "future_covariates"
    output   q̂_τ(y_{end+h}),  τ = 0.5 → point forecast

How such a model works, roughly: the series is cut into patches, each patch is embedded as a token, the series
is scaled per window (so the absolute MW level doesn't matter), and a transformer encoder maps context tokens →
quantiles of the future patches. Pretraining on huge numbers of diverse series is what gives it a "prior"
for seasonality, trends and level shifts.

Hyper-parameters (checkpoint, context length C, covariate set) are chosen on the 4 validation blocks.

⚠ cross_learning=False is essential. With cross_learning=True (library default) all series in a batch are
forecast jointly and share information; since we batch many target days, day D+7's context (which contains
the actual load of D) would leak into the forecast of D.
Runs on the Apple GPU (MPS) if available; one float64 op in Chronos is patched to float32 (see _float32_patch).
Weather = actual temperature ("oracle"), as in 03–10.
"""
from __future__ import annotations
import itertools, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared import protocol, sequence as sq       # noqa: E402
from shared.backtest import run                  # noqa: E402

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
CACHE = HERE / "cache"
COVSETS = {"none": [], "weather": ["hdd"], "full": ["hdd", "holiday", "holiday_near", "dec24_31", "school"]}
_pipes = {}


def _float32_patch():
    """Apple GPU (MPS) has no float64. The only float64 in Chronos-3 inference is a step count in
    chronos3/text_layers.py:context_scale_features (n ≤ 32768, exact in float32). Redefine that function
    with float32; everything else already runs in float32 (benchmarked: max |Δ| vs CPU 0.016 MW, ~2.2× faster)."""
    import inspect
    from chronos.chronos3 import text_layers as tl
    src = inspect.getsource(tl.context_scale_features)
    assert src.count("torch.float64") == 1, "Chronos source changed: re-check the MPS float32 patch"
    exec(src.replace("torch.float64", "torch.float32"), tl.__dict__)


DEVICE = None


def pipeline(name: str):
    global DEVICE
    if name not in _pipes:
        import torch
        from chronos import Chronos3Pipeline
        DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
        if DEVICE == "mps": _float32_patch()
        _pipes[name] = Chronos3Pipeline.from_pretrained(f"amazon/{name}", device_map=DEVICE)
    return _pipes[name]


def table(F: dict, model: str, ctx_days: int, covset: str, days) -> dict:
    """{day: 96-vector} median forecasts for `days`; cached on disk per configuration."""
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{model}_{ctx_days}d_{covset}.npz"
    have = dict(np.load(path, allow_pickle=True)["t"].item()) if path.exists() else {}
    todo = [d for d in days if d not in have]
    if todo:
        y = sq.flat(F["Y"]).astype(np.float32); n = ctx_days * 96; keys = COVSETS[covset]
        cov = {k: np.asarray(v, dtype=np.float32) for k, v in sq.covariates(F).items()}
        inputs = []
        for d in todo:
            i = F["days"].get_loc(pd.Timestamp(d)); end, hend = sq.cut(i)
            item = {"target": y[end - n: end]}
            if keys:
                item["past_covariates"] = {k: cov[k][end - n: end] for k in keys}
                item["future_covariates"] = {k: cov[k][end: hend] for k in keys}
            inputs.append(item if keys else item["target"])
        _, mean = pipeline(model).predict_quantiles(inputs, prediction_length=sq.H, quantile_levels=[0.5],
                                                    cross_learning=False, batch_size=32)
        have.update({d: m[0, -96:].float().cpu().numpy() for d, m in zip(todo, mean)})
        np.savez(path, t=np.array(have, dtype=object))
    return have


def make(F: dict, model: str, ctx_days: int, covset: str, days):
    t = table(F, model, ctx_days, covset, days)
    return lambda history, D: t[D]


if __name__ == "__main__":
    F, Yd = protocol.load_features()
    val_days = [d for d0 in protocol.BLOCKS.values() for d in protocol.block_days(d0)]
    GRID = HERE / "grid_validation.csv"; rows = []
    for model, ctx, cs in itertools.product(["chronos-3-small", "chronos-3"], [14, 28, 91], COVSETS):
        t0 = time.time(); table(F, model, ctx, cs, val_days)
        v, per = protocol.val_long(lambda: make(F, model, ctx, cs, val_days), Yd)
        rows.append({"model": model, "ctx_days": ctx, "covariates": cs, "val_long": v, **per})
        print(rows[-1], f"{time.time() - t0:.0f}s", flush=True)
    G = pd.DataFrame(rows).sort_values("val_long"); G.to_csv(GRID, index=False)
    b = G.iloc[0]; print("\nvalidation grid:\n", G.round(0).to_string(index=False))
    run(make(F, b.model, int(b.ctx_days), b.covariates, protocol.TEST),
        f"11 Chronos-3 zero-shot ({b.model}, {int(b.ctx_days)}d ctx, cov={b.covariates})", HERE, Y=Yd, test_days=protocol.TEST)
    pd.Series(b).to_csv(HERE / "chosen.csv")
