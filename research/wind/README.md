# Wind DE_LU day-ahead — onshore (challenge 6) and offshore (challenge 64)

Same ladder and protocol as solar (`../solar/README.md`): 4 validation blocks × 28 d (`val_long`) choose
hyper-parameters, the 28-day test window (Nov/Dec 2026) is looked at last. Truth = SMARD (the Arena's source).
Weather = **archived day-ahead forecasts only** (Open-Meteo previous runs, 24 h lead until 14:00, 48 h after),
never observations — so the models learn with the forecast errors they will meet in reality.

> **Focus (2026-12-27): model 09 + residual load** (`09_phys_resid_rl`): physics engine (MaStR turbines → hub-height
> wind → power curve) gives the first forecast, a shared neural network learns the difference, with the forecast
> residual load as signal for economic curtailment.

Overview plot and per-kind tables: run `compare.py` (writes `overview.png`, `<kind>/comparison.png`, `<kind>/results.md`).

## Results

### Onshore (mean generation in val: 13.7 GW, installed ≈ 64–68 GW)

| method | val_long | Xmas/NY | spring | summer | autumn | test | R² val / test | nRMSE val | total time |
|---|---|---|---|---|---|---|---|---|---|
| 00 naive (D−2) | 12,554 | 14,616 | 14,190 | 9,262 | 11,387 | 12,723 | −0.36 / −0.34 | 92 % | 0 s |
| 01 ridge (α=100) | 2,357 | 2,473 | 2,208 | 2,295 | 2,442 | 2,871 | 0.952 / 0.932 | 17 % | 8 s |
| 02 Kalman (q=1e-6) | 2,796 | 2,770 | 2,297 | 2,952 | 3,098 | 3,577 | 0.933 / 0.894 | 20 % | <1 s |
| 03 GBDT (large) | 2,390 | 2,706 | 2,080 | 2,451 | 2,278 | 2,788 | 0.951 / 0.936 | 18 % | 90 s |
| 04 MLP (α=10) | 2,401 | 2,519 | 2,021 | 2,626 | 2,394 | 2,765 | 0.950 / 0.937 | 18 % | 65 s |
| 05 Chronos zero-shot | 2,586 | 2,458 | 2,149 | 3,120 | 2,519 | 2,967 | 0.943 / 0.927 | 19 % | 510 s (GPU) |
| 05 history only (diagnostic) | 9,700 | | | | | 11,218 | 0.19 / −0.04 | 71 % | |
| 06 Chronos + MLP (α=1) | 2,310 | 2,434 | 1,972 | 2,641 | 2,133 | **2,541** | 0.954 / 0.947 | 17 % | 525 s |
| **07 ensemble 06 + 01** | **2,180** | 2,274 | 1,954 | 2,322 | 2,153 | 2,584 | 0.959 / 0.945 | 16 % | 532 s |
| 08 physics × gain (MaStR turbines) | 2,986 | 3,277 | 2,255 | 3,175 | 3,126 | 3,629 | 0.923 / 0.891 | 22 % | <1 s |
| 09 physics + NN residual | 2,429 | 2,710 | 2,072 | 2,375 | 2,514 | 2,941 | 0.949 / 0.928 | 18 % | 104 s |
| 09 + forecast residual load | 2,312 | 2,696 | 2,020 | **2,002** | 2,454 | 3,054 | | 17 % | ~2 min |
| ref TSO forecast | 1,729 | 1,856 | 1,808 | 1,652 | 1,585 | 1,975 | 0.974 / 0.968 | 13 % | – |

### Offshore (mean generation in val: 3.3 GW, installed ≈ 9 GW)

| method | val_long | Xmas/NY | spring | summer | autumn | test | R² val / test | nRMSE val | total time |
|---|---|---|---|---|---|---|---|---|---|
| 00 naive (D−2) | 2,941 | 3,332 | 3,234 | 2,357 | 2,735 | 3,260 | −0.57 / −0.73 | 89 % | 0 s |
| 01 ridge (α=100) | 1,017 | 1,176 | 939 | 890 | 1,039 | 1,419 | 0.813 / 0.672 | 31 % | 10 s |
| 02 Kalman (q=1e-6) | 992 | 1,238 | 821 | 969 | 888 | 1,219 | 0.822 / 0.758 | 30 % | <1 s |
| 03 GBDT (small) | 1,036 | 1,213 | 968 | 887 | 1,049 | 1,396 | 0.806 / 0.682 | 31 % | 54 s |
| 04 MLP (α=100) | 1,055 | 1,162 | 1,098 | 938 | 1,008 | 1,593 | 0.799 / 0.586 | 32 % | 38 s |
| 05 Chronos zero-shot | 906 | 993 | 803 | 928 | 890 | 1,200 | 0.851 / 0.765 | 28 % | 253 s (GPU) |
| 05 history only (diagnostic) | 2,254 | | | | | 2,487 | 0.08 / −0.01 | 68 % | |
| 06 Chronos + MLP (α=100) | 910 | 990 | 902 | 876 | 867 | **1,108** | 0.850 / 0.800 | 28 % | 267 s |
| **07 ensemble 05 + 06** | **896** | 983 | 832 | 893 | 868 | 1,147 | 0.855 / 0.785 | 27 % | 267 s |
| 08 physics × gain (MaStR turbines) | 1,095 | 1,354 | 824 | 1,178 | 948 | 1,276 | 0.783 / 0.734 | 33 % | <1 s |
| 09 physics + NN residual | 969 | 1,254 | 815 | 902 | 839 | 1,164 | 0.830 / 0.779 | 29 % | 25 s |
| 09 + forecast residual load | 968 | 1,251 | 838 | 893 | 824 | 1,139 | | 29 % | ~30 s |
| ref TSO forecast | 773 | 916 | 653 | 679 | 817 | 1,139 | 0.892 / 0.788 | 23 % | – |

RMSE in MW. nRMSE = val RMSE / mean actual. Full tables incl. skill and ms/day: run `compare.py`.
Speed: GPU (Apple MPS) only for Chronos (0.25–0.5 s per forecast day, context grows to 728 d); CPU methods run the
5 windows in 5 parallel processes; onshore and offshore chains overlapped (total ≈ 15 min wall).

## Lessons

1. **Wind = weather forecast.** Persistence is worse than the climatological mean (R² < 0) and Chronos without
   weather reaches only R² ≈ 0.1–0.2. The forecast power curve alone correlates 0.95 with onshore output.
2. **Model class barely matters onshore** (ridge, GBDT, MLP within 2 %): the remaining error is the 24–48 h
   wind-speed forecast error, amplified by v³ on the steep part of the power curve. The TSOs are ~25 % better —
   they blend several weather models, use their own turbine registry and near-real-time data.
3. **Offshore: adaptivity beats flexibility (as for solar).** The declared capacity stays at ≈ 9.2 GW in 2025/26,
   but the real output ceiling rose from ~7.1 GW (2024) to ~9.0 GW (Q4 2026: new parks ramping, fewer grid
   limits). Models on `cf = Y/cap` under-forecast autumn/test by 13–17 % of energy; Kalman and Chronos
   (which see recent levels) stay within ±3 %. Offshore relative error (27–32 %) is ~2× onshore: few parks,
   no spatial averaging, step-like curtailment.
4. **Chronos + MLP correction** (the load winner) is again the best single family on test for both kinds; the
   equal-weight ensemble is best on validation.

5. **Physics + NN residual (08/09, the analogue of solar 10a) does not pay off for wind.** `windphys.py` computes
   every MaStR turbine's output from forecast hub-height wind (shear, air density, power curve from specific power);
   a shared net learns factor + offset per weather point. Onshore it lands at ridge level (val 2,429 vs 2,357),
   offshore between the linear models and Chronos (969 vs 992 Kalman / 906 Chronos). Reason
   (`*/09_phys_resid/physics_curve.png`): the physics *shape* is right, but the fleet never exceeds ~60 % of the
   registered capacity (availability, wakes, curtailment; offshore output even falls above 15 m/s, grid limits).
   That level is a 1-D function of wind speed that ridge on a power-curve family learns just as well. For solar
   the physics adds value because sun geometry × panel orientation is genuinely complex; for wind the remaining
   error is the wind forecast itself.

6. **Wind is switched off when solar floods the market** (`diag_curtailment.py` → `curtailment.png`). At the same
   forecast wind, output relative to physics drops to ~0.5 (onshore) / ~0.25 (offshore) at day-ahead prices
   < −50 €/MWh: no market premium at negative prices (EEG 2023, Solarspitzengesetz 2025). Our models over-forecast
   onshore by ~2 GW in those quarter-hours (2.4 % of val+test, 6–10 % of the squared error). Adding a leakage-safe
   **forecast residual load** (`rload.py`: ENTSO-E load forecast − physics solar − physics wind, gains fitted
   before the first validation block) to 09 removes most of it: onshore bias at p < 0 +2,740 → +380 MW, val_long
   2,429 → 2,312 (summer −16 %). Test (Nov/Dec, few negative prices) does not benefit; offshore unchanged.
   Next: a real day-ahead price forecast as input.

## Layout

```
wind/
├── common.py        features (power-curve family pc_r, shear, storm share, u/v, T, GHI), protocol, eval, plots
├── methods/         m00_naive … m07_ensemble, m09_phys_resid (writes 08_physics + 09_phys_resid), ref_tso
├── rload.py         forecast residual load (negative-price risk proxy), diag_curtailment.py: curtailment check
├── windphys.py      physics engine: MaStR turbines → per-cell P_phys (diag_physics.py: fleet power-curve plot)
├── run.py           run.py <onshore|offshore> <method>
├── run_all.sh       whole ladder for both kinds (GPU and CPU chains in parallel)
├── compare.py       → <kind>/results.{md,csv}, <kind>/comparison.png, overview.png, results.md
├── onshore/NN_*/    per method: curves_all_windows.png, example_days.png, daily_rmse.png, forecasts.csv, summary.json, run.log
├── offshore/NN_*/   same
└── logs/            downloads, builds, orchestration
```

Data (local lake, silver): `wind_{kind}.actual.smard`, `wind_{kind}.forecast.tso` (benchmark only),
`wind_{kind}.capacity.entsoe`, weather tables `weather_wind_{kind}` (23 onshore / 7 offshore points).
The dense onshore grid variant (`cells.py`, tag `wind_onshore_dense`) is not ingested into the lake.

## Next ideas
- Offshore level: replace the declared capacity by a recent-output ceiling (e.g. rolling 99th percentile of the
  last 60 days) — the cheapest fix for lesson 3; same idea for solar.
- Several weather models (ICON-D2, ECMWF, GFS via Open-Meteo `models=`) as separate features: forecast diversity
  is what the TSOs exploit.
- Probabilistic formats: wind errors are large and skewed → quantile challenges reward good uncertainty.
