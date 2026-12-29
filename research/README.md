# Research: backtests and experiments (Energy Arena, DE_LU)

Everything here is offline: walk-forward backtests, model comparisons, studies.
Live forecasting for actual submissions lives in `../arena/`.

```
research/
├── exploration/  first data explorations (01_load_inputs_outputs)
├── shared/   common infrastructure: data download (ENTSO-E, SMARD, Open-Meteo), weather forecasts,
│             walk-forward backtest, plotting
├── load/     Total Load (challenge 20)        00–16, results: load/README.md   winner: 16 (docs/learning/03_load_winner.md)
├── solar/    Solar Generation (challenge 4)   00–10, results: solar/README.md   focus: 10a residual (docs/learning/06_solar_focus.md)
├── wind/     Wind Onshore (challenge 6) + Offshore (challenge 64)   00–09 for both, results: wind/README.md   focus: 09 + residual load (docs/learning/07_wind_focus.md)
└── price/    Day-Ahead Price (challenge 2)   01–05, results: price/README.md   best: 05 Chronos + MLP residual (docs/learning/08_price_ladder.md)
```

Run any script from its own folder with the single venv, e.g.
`cd load/16_chronos_adaptive && ../../../energy-arena-participate/.venv/bin/python model.py run u24 728`.

Wind: `cd wind && ../../energy-arena-participate/.venv/bin/python run.py onshore 01_ridge` (or `./run_all.sh`).
