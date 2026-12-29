"""
Model 12 — deep sequence models trained on our data (Nixtla `neuralforecast`): N-HiTS and TFT.

Both map a window of the past plus known-future covariates directly to the whole horizon (MIMO):

    ŷ_{n+1 … n+192} = f_θ( y_{n−L+1 … n},  x_{n−L+1 … n+192} )        L = input_size, x = covariates

  N-HiTS  stacks of MLP blocks. Each block sees a max-pooled (down-sampled) input, predicts a few "knots" of the
          horizon and interpolates them; block outputs are summed and each block's backcast is subtracted from the
          input (residual stacking, as in N-BEATS). Low-frequency blocks → trend/level, high-frequency → intraday.
  TFT     Temporal Fusion Transformer: variable-selection networks (gated, per-covariate weights) → LSTM
          encoder/decoder → multi-head attention over time → quantile/point outputs. Designed for known-future inputs.

Training: windows sampled from the whole history (2020+) up to D−2 of the first day of each 28-day block; the
last 28 days before that are a chronological validation slice for early stopping. One fit per block (weights
frozen inside the block, the input window slides daily); 05 refits weekly, so this is slightly disadvantaged.
Loss = MSE (the Arena scores RMSE; the library default MAE would estimate the median instead of the mean).
Scaling: GLOBAL standardisation of y and every covariate (μ, σ from the training rows only), scaler_type="identity".
  Why not the library's per-window scaler ("robust"): neuralforecast scales the covariates with the statistics of
  the input window too (scale = MAD + 1e-6). A flag that is 0 throughout the window (holiday, Dec 24/31, school
  share) and 1 in the horizon becomes ≈ 10⁶ → exploding loss spikes and divergence (first grid run: 9,000+ MW).
Weather = actual temperature ("oracle"), as in 03–11.

Cross-day leakage check: every target day is a separate series ("unique_id") whose rows end at D−2; futr_df
holds only covariates. The fitted weights only saw data ≤ (first block day − 2).
"""
from __future__ import annotations
import itertools, logging, os, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared import protocol, sequence as sq       # noqa: E402
from shared.backtest import run                  # noqa: E402

warnings.filterwarnings("ignore")
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR); logging.getLogger("lightning").setLevel(logging.ERROR)
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
HERE = Path(__file__).parent
TRAIN_START = "2020-01-08"
EXOG = ["hdd", "dark", "holiday", "holiday_near", "dec24_31", "school", "weekend", "dow_sin", "dow_cos", "tod_sin", "tod_cos"]


def frame(F: dict) -> pd.DataFrame:
    """Long-format frame [ds, y, covariates…] for the whole flat series."""
    cov = sq.covariates(F)
    dow = np.repeat(F["days"].dayofweek.values, 96)
    cov["dow_sin"], cov["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    df = pd.DataFrame({"ds": sq.timestamps(F), "y": sq.flat(F["Y"]), **{k: cov[k] for k in EXOG}})
    return df


def build_model(kind: str, input_days: int, seed: int, max_steps: int):
    from neuralforecast.losses.pytorch import MSE
    from neuralforecast.models import NHITS, TFT
    common = dict(h=sq.H, input_size=input_days * 96, futr_exog_list=EXOG, loss=MSE(), max_steps=max_steps,
                  early_stop_patience_steps=5, val_check_steps=100, scaler_type="identity", random_seed=seed,
                  accelerator="cpu", enable_progress_bar=False, enable_model_summary=False, logger=False)
    if kind == "nhits":
        return NHITS(n_pool_kernel_size=[16, 4, 1], n_freq_downsample=[48, 8, 1], **common)
    return TFT(hidden_size=64, windows_batch_size=256, num_lr_decays=3, **common)


def make(F: dict, df: pd.DataFrame, kind: str, input_days: int, seeds=(0,), max_steps: int = 1500):
    from neuralforecast import NeuralForecast
    days = F["days"]; state = {}
    n_in = input_days * 96

    def fit(i_first: int):
        end, _ = sq.cut(i_first)
        tr = df.iloc[:end]; tr = tr[tr.ds >= TRAIN_START].assign(unique_id="DE_LU")
        tr = tr.dropna(subset=["y"])
        cols = ["y"] + EXOG
        mu, sd = tr[cols].mean(), tr[cols].std() + 1e-6           # global, training rows only
        nf = NeuralForecast(models=[build_model(kind, input_days, s, max_steps) for s in seeds], freq="15min")
        nf.fit(tr.assign(**((tr[cols] - mu) / sd)), val_size=28 * 96)
        return nf, mu, sd

    def forecast(history, D):
        i = days.get_loc(pd.Timestamp(D))
        if "nf" not in state:
            state["nf"] = fit(i)
        nf, mu, sd = state["nf"]; end, hend = sq.cut(i)
        z = df.iloc[end - n_in: hend].copy(); z[mu.index] = (z[mu.index] - mu) / sd
        ctx = z.iloc[:n_in].assign(unique_id="D")
        fut = z.iloc[n_in:].drop(columns="y").assign(unique_id="D")
        p = nf.predict(df=ctx, futr_df=fut)
        cols = [c for c in p.columns if c not in ("unique_id", "ds")]
        return p[cols].to_numpy().mean(1)[-96:] * sd["y"] + mu["y"]   # mean over seeds, back to MW, keep day D
    return forecast


if __name__ == "__main__":
    F, Yd = protocol.load_features(); df = frame(F)
    GRID = HERE / "grid_validation.csv"; rows = []
    # TFT ("tft", 7) was dropped from the grid: on an 18 GB laptop its LSTM+attention over 864 quarter-hour steps
    # ran out of memory. To try it, use hourly data or a shorter input_size.
    configs = [("nhits", 7), ("nhits", 14)]
    for kind, inp in configs:
        t0 = time.time()
        v, per = protocol.val_long(lambda: make(F, df, kind, inp), Yd)
        rows.append({"model": kind, "input_days": inp, "val_long": v, **per})
        print(rows[-1], f"{time.time() - t0:.0f}s", flush=True)
    G = pd.DataFrame(rows).sort_values("val_long"); G.to_csv(GRID, index=False)
    b = G.iloc[0]; print("\nvalidation grid:\n", G.round(0).to_string(index=False))
    seeds = (0, 1, 2)                                             # final model: 3-seed ensemble, as 05/09
    run(make(F, df, b.model, int(b.input_days), seeds=seeds),
        f"12 {'N-HiTS' if b.model == 'nhits' else 'TFT'} ({int(b.input_days)}d input, 3 seeds)", HERE, Y=Yd, test_days=protocol.TEST)
    pd.Series(b).to_csv(HERE / "chosen.csv")
