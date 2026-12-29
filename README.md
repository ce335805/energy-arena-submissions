# Energy Arena submissions (DE_LU)

Forecasting models for the [Energy Arena](https://energy-arena.org) day-ahead challenges in the German–Luxembourg
bidding zone: total load, solar, wind onshore/offshore and day-ahead price.

```
├── research/   offline: walk-forward backtests, model ladders, experiments   (research/README.md)
└── pipeline/   live: daily forecasts and payloads for submission              (pipeline/README.md)
```

This repository contains code only. The data (downloaded from ENTSO-E, SMARD, Open-Meteo, Energy-Charts) lands in a
local `data/` folder when the scripts run, as do all run outputs (forecasts, plots, result tables).

Setup: the scripts expect the official starter repo
[energy-arena-participate](https://github.com/zubasa107/energy-arena-participate) cloned next to `research/` and
`pipeline/`. Its virtual environment (`energy-arena-participate/.venv`) is the one Python environment for everything,
and its `.env` holds the API keys (`ARENA_API_KEY`, `ENTSOE_API_KEY`).

## Daily routine (current)

```bash
cd pipeline
../energy-arena-participate/.venv/bin/python run.py                  # dry run: forecasts for tomorrow → payloads/<D>/
../energy-arena-participate/.venv/bin/python submit_saved.py <D>     # submit the saved payloads (manual, explicit)
../energy-arena-participate/.venv/bin/python score.py --refresh      # once the actuals are published
```

The price challenge closes at 12:00, the others at 18:00 (Europe/Berlin, the day before the target day).
