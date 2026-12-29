# Pipeline: live forecasting for Energy Arena submissions (DE_LU)

`research/` answers *which model is best* (offline backtests).
`pipeline/` answers *what is tomorrow's forecast* (live, once per day, before the deadline).

```mermaid
flowchart LR
    R["research/<br/>backtests, model choice"] -- "chosen config + training code" --> F["pipeline/forecasters/<br/>predict(day)"]
    SRC["ENTSO-E, SMARD, Energy-Charts,<br/>Open-Meteo, Yahoo"] --> LAKE["data/ lake<br/>bronze → silver"]
    LAKE --> F
    F --> G["data/gold/forecasts<br/>+ run manifest"]
    G --> QA["QA gate"] --> SUB["pipeline.submit<br/>(manual, y/N)"]
    SUB --> API["Energy Arena API"]
    LAKE -- "truth" --> SC["steps/score.py → data/gold/scores"]
    G --> SC
```

## Layout

```
pipeline/
├── lake/            data platform: ingest (per source) → bronze, clean → silver (bitemporal), as-of reads,
│                    catalog.yaml (every series, when its values become known, benchmark-only flags)
├── forecasters/     one module per target (load, solar, wind, price): features → predict(day)
├── steps/           qa.py (QA gate), score.py (scores from silver truth → data/gold/scores)
├── schedule/        launchd plists + install.sh (not installed by default)
├── challenges.yaml  deadlines + information sets per challenge;  qa_rules.yaml  QA thresholds
├── daily.py         ingest → predict → qa → report, one manifest per run (data/gold/runs/<D>/)
├── submit.py        manual submit of QA-passed stored forecasts, asks [y/N], records data/gold/submissions
├── report.py        daily review report (md + png) per run
├── scheduler.py     catch-up runs before each deadline (− 45 min), for launchd
├── forecast_store.py  model_registry.py  features.py  manifest.py  infoset.py  challenges.py
├── tests/           pytest suite (python -m pytest from the repo root)
├── dispatch.py      challenge id → forecaster subprocess, DST slot mapping, Arena payload
├── arenalib.py      helpers shared by the forecasters (research imports, prepared stamps, own load check, CLI)
└── artifacts/ logs/ forecaster caches and logs (git-ignored); payloads/ scores/ hold old-routine outputs
```

## Rules

- **Reuse research code, don't copy it.** Forecasters import feature and model code from `research/`
  so training and serving compute features identically (avoids training–serving skew).
- **A human presses the button.** `pipeline.daily` never submits; `pipeline.submit` sends only QA-passed
  forecasts after a `[y/N]` confirmation. It is the only way forecasts leave this machine.
- **The starter repo is a library, not a route.** `pipeline.submit` uses its challenge lookup; its own
  `run_daily_submissions.py` route is retired (the local `custom_model.py` is a stub that raises).

## Targets and deadlines

| Target | Challenges (point / quantile / ensemble) | Model (from research) | Deadline |
|---|---|---|---|
| Total load | 20 / 22 / 24 | load 16 Chronos adaptive | 18:00 D−1 |
| Solar | 4 / 10 / 16 | solar 10a physics + NN residual | 18:00 D−1 |
| Wind onshore | 6 / 12 / 18 | wind 09 + residual load | 18:00 D−1 |
| Wind offshore | 64 / 65 / 66 | wind 09 + residual load | 18:00 D−1 |
| Day-ahead price | 2 / 8 / 14 | price 05 Chronos + MLP residual | 12:00 D−1 |

## Running it

Nothing is ever submitted automatically:

```bash
PY=energy-arena-participate/.venv/bin/python                  # from the repo root
$PY -m pipeline.daily --date 2026-12-30                       # ingest → predict → QA → report
$PY -m pipeline.daily --date 2026-12-30 --targets price --no-ingest
$PY -m pipeline.submit --date 2026-12-30                      # summary table, then "Submit these N forecasts? [y/N]"
$PY -m pipeline.steps.score                                   # score all stored forecasts with complete truth
$PY -m pipeline.report --date 2026-12-30                      # data/gold/runs/2026-12-30/report.md
sh pipeline/schedule/install.sh                               # optional: launchd 09:30 (price) + 13:00 (rest)
```

Single forecasters can be run on their own for debugging, e.g. `$PY pipeline/forecasters/solar.py 2026-12-28`.

## How a run works

```mermaid
flowchart TB
    DAILY["pipeline.daily"] --> ING["lake ingest → bronze → silver<br/>(the only code that downloads)"]
    ING --> DISP["dispatch.py (own process per target)"]
    SIL[("silver")] -. "research/shared loaders<br/>via lakeio" .-> DISP
    DISP --> L["forecasters/load.py<br/>load, temperature → Chronos + MLP<br/>saves own load base to silver"]
    DISP --> S["forecasters/solar.py<br/>weather → pvlib physics → 10a net"]
    DISP --> W["forecasters/wind.py onshore|offshore<br/>weather → windphys → 09+RL net"]
    DISP --> P["forecasters/price.py<br/>prices, fuel, outages, neighbours<br/>→ Chronos + MLP"]
    S -. "solar caches (ghi, P_phys)" .-> W
    L -. "own load base (forecast.load.m16_base)" .-> W & P
    L & S & W & P --> FS["data/gold/forecasts"] --> QA["QA gate → passed / blocked"]
```

- **One data path.** The ingest step is the only code that talks to data APIs. Forecasters and research read silver
  through the loaders in `research/shared/` (`history`, `entsoe_data`, `smard_gen`, `market_data`,
  `weather_forecast`, `own_load`), which all go through `research/shared/lakeio.py` (latest values; a missing
  series raises instead of turning into NaN features). `refresh=` arguments of the loaders are no-ops.
- Each forecaster rebuilds the research caches (`research/*/cache`) from those loaders, then trains on all days
  ≤ D−2 (≤ D−1 for price) and predicts D. Stamps in `artifacts/prepared/` prevent rebuilding twice within 3 h
  (e.g. onshore + offshore).
- **Own load forecast.** The load forecaster saves the load model 16 Chronos *base* (no MLP) to silver as
  `forecast.load.m16_base.s00…s95` (one daily series per wall-clock slot, so DST days keep all 96 model slots).
  Wind and price use it instead of the TSO load forecast. The *submitted* load forecast is `forecast.load.own`.
- **Benchmarks stay benchmarks.** TSO forecasts are `model_input: false` in the catalog; reading them needs
  `purpose="benchmark"` (report comparison line, research comparison variants).
- Weather cutoff: 18:00 targets use day1 forecasts for hours ≤ 14:00 (default caches), price uses ≤ 06:00
  (`*_wx6` caches, `WX_DAY1_LAST=6`), exactly as in the backtests.
- Chronos tables (load, price) are kept in `artifacts/load|price/` (seeded from the research cache; only new
  days are computed). Solar / wind nets train in ~30 s per seed set, so they are retrained on every run.

## Known gaps / caveats

- Only point forecasts; quantile / ensemble challenges are rejected by `dispatch.py` on purpose.
- Price: on days when Energy-Charts is down, neighbour prices are missing and the price forecaster fails.
- Load: temperature for D−1, D is a forecast here (backtest used actuals → expect ≈ +45 MW RMSE).
- Price outages: the REMIT API serves the latest message versions only (as in the backtest); silver keeps every
  availability period of a notice (one row per event_id, revision, start, end).
- Reads are latest values, not as-of the information-set cutoff (that is the next step; it will change backtest
  numbers slightly, so it needs its own before/after evaluation).
- Capacity proxies from ENTSO-E per year end in 2026 (solar/wind `F["cap"]`, not used by the chosen models;
  MaStR capacities are used instead). Refresh the MaStR snapshot (`data/mastr/`) every few weeks.
