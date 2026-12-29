# Research: backtests and experiments (Energy Arena, DE_LU)

Everything here is offline: walk-forward backtests, model comparisons, studies.
Live forecasting for actual submissions lives in `../pipeline/`.

```
research/
├── exploration/  first data explorations (01_load_inputs_outputs)
├── shared/   common infrastructure: data loaders (read the local data lake via lakeio.py), weather point sets,
│             walk-forward backtest, plotting
├── load/     Total Load (challenge 20)        00–16, results: load/README.md   winner: 16
├── solar/    Solar Generation (challenge 4)   00–10, results: solar/README.md   focus: 10a residual
├── wind/     Wind Onshore (challenge 6) + Offshore (challenge 64)   00–09 for both, results: wind/README.md   focus: 09 + residual load
└── price/    Day-Ahead Price (challenge 2)   01–05, results: price/README.md   best: 05 Chronos + MLP residual
```

Data: research never downloads. Fill or update the lake first with
`../energy-arena-participate/.venv/bin/python -m pipeline.lake.ingest.run` (from the repo root:
`energy-arena-participate/.venv/bin/python -m pipeline.lake.ingest.run`). The loaders' `refresh=` arguments are
kept for compatibility and do nothing. Exceptions: the early load models 00–04 still read the pre-lake files
`data/smard_load_de_lu.csv` / `data/temperature_de.csv`, and the solar/wind physics read MaStR from `data/mastr/`.

Run any script from its own folder with the single venv, e.g.
`cd load/16_chronos_adaptive && ../../../energy-arena-participate/.venv/bin/python model.py run u24 728`.

Wind: `cd wind && ../../energy-arena-participate/.venv/bin/python run.py onshore 01_ridge` (or `./run_all.sh`).
