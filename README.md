# Energy Arena submissions (DE_LU)

Forecasting models for the [Energy Arena](https://energy-arena.org) day-ahead challenges in the German–Luxembourg
bidding zone: total load, solar, wind onshore/offshore and day-ahead price.

```
├── research/   offline: walk-forward backtests, model ladders, experiments   (research/README.md)
└── pipeline/   live: data lake, daily forecasts, QA, submission              (pipeline/README.md)
```

This repository contains code only. The data (ENTSO-E, SMARD, Open-Meteo, Energy-Charts, Yahoo) is downloaded by
one component, the pipeline's lake ingest (`python -m pipeline.lake.ingest.run`, also the first step of
`pipeline.daily`), into a local `data/` lake. Research backtests and live forecasters both read from there.
All run outputs (forecasts, plots, result tables) also stay local.

Setup: the scripts expect the official starter repo
[energy-arena-participate](https://github.com/zubasa107/energy-arena-participate) cloned next to `research/` and
`pipeline/`. Its virtual environment (`energy-arena-participate/.venv`) is the one Python environment for everything,
and its `.env` holds the API keys (`ARENA_API_KEY`, `ENTSOE_API_KEY`).

## Daily routine

```bash
PY=energy-arena-participate/.venv/bin/python               # from the repo root
$PY -m pipeline.daily                                      # forecasts for tomorrow: ingest → predict → QA → report
$PY -m pipeline.submit --date <D>                          # manual: shows the QA-passed forecasts, asks [y/N]
$PY -m pipeline.steps.score                                # once the actuals are published
```

The price challenge closes at 12:00, the others at 18:00 (Europe/Berlin, the day before the target day).
