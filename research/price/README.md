# Day-ahead price DE-LU (Arena challenge 2 · point forecast · RMSE €/MWh)

Deadline **12:00 on D−1** (= auction gate closure), so the information set is earlier than for load/solar/wind:
prices up to end of D−1, ENTSO-E load forecast, our solar/wind physics on weather runs with day1 only ≤ 06:00
(`WX_DAY1_LAST=6`, caches `*_wx6.pkl`), residual load RL = load − solar − wind. Details: `common.py` docstring.
Protocol as everywhere: 4 validation blocks × 28 d (choose hyper-parameters) + test 2026-11-13 … 12-10.

| # | Method | val_long | Xmas | spring | summer | autumn | **test** | test MAE |
|---|---|---|---|---|---|---|---|---|
| 05 | Chronos (04) + MLP residual (α=100) | **25.4** | 17.6 | 22.5 | 33.0 | 25.8 | **50.8** | 25.9 |
| 04 | Chronos-3-small zero-shot, hourly, 728 d, all covariates | 26.1 | 17.7 | 21.4 | 34.9 | 27.0 | 53.0 | 25.4 |
| 03+ | GBDT + extra covariates | 30.3 | 20.7 | 22.1 | 35.7 | 38.4 | 63.4 | 32.8 |
| 03 | GBDT (HistGradientBoosting, pooled slots) | 32.0 | 20.8 | 22.9 | 38.7 | 40.5 | 65.4 | 35.5 |
| 02+ | LEAR + extra covariates | 34.3 | 20.7 | 22.7 | 44.5 | 42.1 | 81.9 | 39.8 |
| 02 | LEAR (96 per-slot lassos, daily recalibration) | 35.0 | 21.8 | 22.6 | 45.6 | 42.9 | 80.0 | 39.6 |
| 01 | naive ½[p(D−1) + p(D−7)] | 54.5 | 35.4 | 47.9 | 54.7 | 73.1 | 105.0 | 65.2 |

Chronos grid (val_long): history only 42.0 · + fundamentals (load/solar/wind/RL) 27.5 · + all covariates 26.9 (364 d) /
**26.1 (728 d)** · native 15-min, 56/91 d context 27.2. "Extra covariates" = TTF gas, CO₂ (EUA tracker), REMIT outages
DE + FR, neighbour prices FR NL BE AT CH CZ PL DK1 NO2 (D−1, past only).

Comparison plot and full table: run `compare.py` (writes `comparison.png`, `results.md`).

## Lessons
1. **The test window is a different regime**: mean 244 €/MWh (val blocks 90–220), gas 85 vs 45 €/MWh in summer, spikes to
   994 €/MWh (Dunkelflaute 3/4/7 Dec). Those 3 days carry **74–80 % of the test squared error** of every model.
   Without them: 04 = 25.3, 05 = 27.7, 03 = 33.8 → 05's test gain over 04 comes only from the spike days.
2. **Fundamentals are the big step** for Chronos (42 → 27.5); the extra market data add another ~5 % (→ 26.1).
   For LEAR/GBDT the extra covariates add 2–5 % on validation.
3. **Chronos beats the classic EPF models** by ~20 % on validation and test, zero-shot. Long context (728 d) helps.
4. **MLP residual on top of Chronos: +3 % val** (≈ seed noise), chose the strongest regularisation on the grid edge (α=100).
5. **asinh transform hurts under RMSE** (LEAR 35 → 41): it down-weights spikes, which RMSE punishes. (It needs BOTH target
   and price inputs transformed — transforming only the target made sinh() explode: RMSE 150–290.)
6. Trees with lag features follow the level shift reasonably (the lags carry the level); LEAR under-forecasts the test
   (bias −11 to −15 €/MWh).

## Data caveats
- **Outages**: the ENTSO-E API returns only the *latest* version of each REMIT message. Rule: count an outage if
  announced before 10:00 D−1 **or** already running then (REMIT: publication within 1 h). Residual leakage: later
  revisions of size/end date of ongoing outages. FR 2024-11 failed to download (HTTP 599; training history only).
- **Neighbour prices** from the Energy-Charts API (Fraunhofer ISE, CC BY 4.0) because ENTSO-E was overloaded.
- **CO₂** = WisdomTree Carbon ETC (`CO2.L`, tracks EUA futures), gas = TTF front month (`TTF=F`), both via Yahoo, close of
  D−2. Coal (API2) has no free series after 2025-12 → not used.

## Layout
`common.py` features/protocol/eval · `methods/m0N_*.py` · `run.py <method>` · `compare.py` → results.md, comparison.png ·
`<method>/` forecasts.csv, summary.json, curves_all_windows.png · data: `../shared/market_data.py` (reads the lake).
