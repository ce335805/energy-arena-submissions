# Models for challenge 20 (Total Load, DE_LU, point)

One folder per model. Each `NN_name/model.py` defines

```python
def forecast(history: pd.DataFrame, target_day: date) -> np.ndarray:  # shape (96,)
```

and running it performs a walk-forward backtest and writes `backtest.png`,
`backtest_*.csv` into its folder.

```bash
PY=../../../energy-arena-participate/.venv/bin/python
$PY 02_linear_regression/model.py   # backtest one model
$PY compare.py                      # compare all → comparison.png / comparison.csv
```

## Data representation (`shared/data.py`)

`Y[day, slot]`: local calendar days × 96 quarter-hour slots (MW), from SMARD,
cached in `../data/`. DST days are mapped onto 96 slots.

## Evaluation (`shared/backtest.py`)

Walk-forward over the last 28 complete days. For target day D the model only
receives days ≤ D−2 (what is complete at the 18:00 deadline on D−1), refits on
that, and is scored on day D. Metric: RMSE over all 96·28 points (= Arena's
primary metric). Truth here is SMARD; the Arena scores against ENTSO-E, so
absolute numbers differ slightly.

## Results so far (test window 2026-11-13 .. 2026-12-10)

| model | test RMSE 28d | test last 7d | test bias | val_long (4 blocks) | val Xmas/NY |
|---|---|---|---|---|---|
| 00 naive (D−2), the starter baseline | 8,612 | 7,641 | −223 | – | – |
| 01 seasonal naive (D−7) | 3,233 | 1,748 | −1,190 | – | – |
| 02 linear regression, global weights | 3,254 | 2,370 | −1,857 | – | – |
| 02 (variant) same, 56-day training window | 2,380 | – | −549 | – | – |
| 03 temperature + calendar, no past load (variant D) | 4,814 | 5,899 | −3,242 | – | – |
| 04 seasonal naive + ΔHDD + Δdark | 2,214 | 1,488 | −944 | – | – |
| 05 MLP, calendar+weather+daylight+lags, 2020+ (seeds 0–2; 10-seed mean 1,707 ± 70) | 1,676 | 1,576 | −135 | 1,908 | 2,526 |
| 06 gradient-boosted trees (pointwise, 2022+, 600 it, 31 leaves) | 2,020 | 1,682 | −389 | 2,141 | 2,626 |
| 07 analog / kNN, level-scaled (k=5) | 2,397 | 1,834 | −132 | 3,102 | – |
| 08 Kalman-adaptive seasonal naive (tuned on non-holiday days) | 2,143 | 1,689 | +66 | (2,901, non-holiday days only) | – |
| 09 analog baseline + MLP (+year trend; validation preferred 09b) | 1,720 | 1,692 | −377 | 2,020 | 2,750 |
| 10 MSTL (16 wk) + daily dynamic regression on HDD/holidays | 1,818 | 1,498 | −83 | 3,275 | 5,081 |
| 11 Chronos-3 zero-shot (base, 91 d context, HDD+holiday covariates) | 1,573 | 1,430 | −405 | 2,790 | 4,603 |
| 12 N-HiTS (7 d input, futr. covariates, global scaling, 3 seeds) | 2,208 | 2,253 | −6 | 1,950 | 2,304 |
| 13 (dev) Chronos-3-tiny base + MLP residual correction (α=1) | 1,478 | 1,445 | −14 | 1,803 | 2,294 |
| 13 Chronos-3-small base (cov=full) + MLP residual correction (α=0.01) | 1,353 | 1,438 | −178 | 1,753 | 2,374 |
| **13 Chronos-3-small base (cov=HDD+holiday) + MLP residual correction (α=0.01)** | **1,335** | 1,473 | +139 | **1,732** | **2,353** |
| 14 TabPFN-4 zero-shot (client API, 91 d context, HDD+holiday covariates) | 1,734 | 1,439 | −289 | 2,780 | 4,307 |
| 14b TabPFN-4 zero-shot (client API, 60 d + same date ±14 d of all past years, calendar features + t_days) | 1,733 | 1,806 | −351 | 1,881 | 2,026 |
| 15a Chronos-3-small hourly, 364 d context, spline upsampling to 15 min (base only) | 1,470 | 1,384 | −324 | 2,434 | 4,074 |
| 15 Chronos-3-small hourly 364 d + spline + MLP residual correction (α=0.01) | 1,382 | 1,353 | +17 | 1,714 | 2,318 |
| 16 Chronos-3-small hourly, 728 d context + spline + MLP (α=1) — base alone: val 1,956 / test 1,495 | 1,400 | 1,224 | −187 | 1,681 | 2,171 |
| 16 Chronos-3-small adaptive 12-bin grid, 728 d context + spline + MLP (α=0.01) — base alone: val 2,314 / test 1,520 | 1,466 | 1,596 | −309 | 1,648 | 2,092 |

Read the two halves together: the test window (Nov/Dec, no holidays, steady weather) flatters models that only
extrapolate the recent context (10, 11); the 4 validation blocks cover a whole year incl. Christmas.
11 is best on test but poor at Christmas (its max context of 341 days never contains last year's Christmas);
12 is the mirror image (global model trained on 6 years → best Christmas, weak on test).
13 combines the two (Chronos base + an MLP trained on 7 years of walk-forward Chronos residuals) and is the
first model that is best on both test and validation. Base alone (13a, small): test 1,490 / val 2,820.
Covariate ablation for the Chronos base (val_long after MLP correction, small): full 1,753 · HDD only 1,756 ·
HDD+holiday 1,732 — a tie within seed noise (ranking flips on tiny), so the simpler/faster HDD+holiday base
(35 vs ~72 min) is the pick; the Christmas flags are better learned by the correction. Logs: `13_chronos_residual/run_small_*.log`.

**Load winner: 16, hourly 728 d + spline + MLP (α=1).** Seed check with 10 repeats of the 3-MLP ensemble
(`16_chronos_adaptive/seeds.py`, results in `seeds/`), mean ± std:
13 val 1,736 ± 35 / test 1,381 ± 34; 16 val 1,660 ± 14 / test 1,452 ± 40. 16 is better on val by 76 MW
(t ≈ 6), 13 is better on test by 72 MW (t ≈ 4). Both differences are real, not seed noise: they come from
*which days* are scored. 16 is picked by the protocol rule (112 val days over 4 seasons vs 28 test days in
Nov/Dec). It wins Xmas/NY (2,137 vs 2,340) and autumn, ties in spring/summer, and is 2.5× more seed-stable.
The single-run test numbers in the table were lucky seeds (13: 1,335 vs a mean of 1,381).
Ridge instead of the MLP on the 16 base: val 1,684 / test 1,469 (α=1), simpler but worse on test and at Xmas.

Notes: 05–13 use the long history (2020+, `shared/history.py`), hyper-parameters chosen on 4 validation blocks
(`shared/protocol.py`), never on test. 05 numbers vary by about ±70 MW with the random seed (see `05_mlp/seedstudy.png`).
Real day-ahead weather forecasts instead of actual temperature cost the MLP about +45 MW (`05_mlp/weatherstudy.py`).
Caution for model 05 (overfitting, seed noise, rules for changes): see `docs/notes/load_05_mlp_notes.md` (local notes, not in git).

Arena leaderboard, `NaiveBenchmark`, 7 days to 2026-12-10: 1,689. This matches
our 01 (1,748), not our 00 (7,641), which strongly suggests the Arena's benchmark
is the weekly naive (not confirmed in the docs).

## Sequence models (10–12): extra dependencies and pitfalls

Installed into the same venv: `statsmodels`, `neuralforecast` (pulls torch/lightning), `chronos-forecasting`.
`statsforecast` was NOT installed: it forces pandas < 3 (the venv uses pandas 3.1). Shared helper: `shared/sequence.py`
(flat quarter-hour series, information cut at end of D−2, horizon 192 = D−1 + D).

- 10: SARIMAX at 15-min resolution was tried first and failed (AR at unit root, β_HDD 10× too big, exploding
  192-step forecasts); the regression now runs on daily means.
- 11: `cross_learning=False` is required (otherwise batched target days leak into each other). CPU only (MPS lacks
  float64). Forecasts are cached in `11_chronos/cache/`.
- 12: neuralforecast's per-window scaler also scales covariates (MAD + 1e-6) → 0/1 flags explode to ~10⁶. Use global
  standardisation (`scaler_type="identity"`); the broken run is kept in `grid_validation_robust_scaler_broken.csv`.
  TFT was dropped: out of memory at quarter-hour resolution on 18 GB.

## Adding a model

Copy a folder, e.g. `02_linear_regression` → `03_my_idea`, change `forecast` and `NAME`.
