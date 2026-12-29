"""
Live Total Load forecast (challenge 20) = research model 16 (u24 grid, 728 d context, MLP residual α = 1).

    ŷ_D = B_D + f_θ(x_D)
    B_D  Chronos-3-small, hourly, context = 728 d up to D−2, covariates HDD + holiday, spline → 15 min
    f_θ  3-seed MLP on [calendar, HDD(96), daylight(96), B_D], trained on residuals of days ≤ D−2

Same code path as the backtest (research/load/16_chronos_adaptive + 13_chronos_residual); only differences:
  - the day index is extended to D (features.build(until=D))
  - temperature for D−1, D is the current forecast (backtest: actuals → expect ≈ +45 MW RMSE)
  - the Chronos base table is cached in pipeline/artifacts/load/ (seeded from the research cache)
Inputs (load, temperature, holidays) come from the data lake; the ingest step is the only downloader.
"""
from __future__ import annotations
import shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datetime import date
import numpy as np, pandas as pd
import arenalib as A

GRID, CTX, MODEL, KIND, ALPHA = "u24", 728, "chronos-3-small", "mlp", 1.0
CACHE = A.ARTIFACTS / "load"


def predict(D: date, refresh: bool = True) -> np.ndarray:
    """refresh is accepted for the CLI and ignored: inputs come from the lake (filled by the ingest step)."""
    from shared import features
    m16 = A.load_module("m16", A.RESEARCH / "load/16_chronos_adaptive/model.py")
    CACHE.mkdir(parents=True, exist_ok=True)
    name = f"{MODEL}_{GRID}_{CTX}d.npz"
    if not (CACHE / name).exists():                       # seed with the backtest table (identical computation)
        shutil.copy(m16.CACHE / name, CACHE / name)
    m16.CACHE = CACHE

    F = features.build(refresh=False, until=D)
    days = F["days"]; i = days.get_loc(pd.Timestamp(D))
    y2 = F["Y"].iloc[i - 2]
    if not np.isfinite(y2.values).all():
        raise RuntimeError(f"load for D−2 = {days[i - 2].date()} incomplete: context would end early")
    if not np.isfinite(F["weather"].iloc[i].values).all():
        raise RuntimeError(f"no temperature forecast for {D}")
    # every day ≥ FIRST_DAY needs a base (MLP training set); only days missing in the cache are computed
    T = m16.base_table(F, GRID, CTX, list(range(m16.m13.FIRST_DAY, i + 1)), MODEL)
    B = m16.base_matrix(F, T, GRID)
    from shared import own_load                           # own load forecast (base) for wind + price inputs
    own_load.export(until=D)
    forecast = m16.m13.make_model(F, B, KIND, ALPHA)
    y = np.asarray(forecast(None, D), dtype=float)
    assert y.shape == (96,) and np.isfinite(y).all()
    return y


if __name__ == "__main__":
    A.cli(predict)
