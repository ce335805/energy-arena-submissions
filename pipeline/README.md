# Pipeline: live forecasting for Energy Arena submissions (DE_LU)

`research/` answers *which model is best* (offline backtests).
`pipeline/` answers *what is tomorrow's forecast* (live, once per day, before the deadline).

```mermaid
flowchart LR
    R["research/<br/>backtests, model choice"] -- "chosen config + training code" --> F["pipeline/forecasters/<br/>predict(day)"]
    A["pipeline/artifacts/<br/>frozen fitted models"] --> F
    D["fresh data<br/>ENTSO-E, Open-Meteo, market"] --> F
    F --> H["energy-arena-participate/custom_model.py<br/>(thin shim → arena)"]
    H --> P["pipeline/payloads/YYYY-MM-DD/"]
    P -- "dry run: score later" --> S["pipeline/scores/"]
    P -. "real submit (later)" .-> API["Energy Arena API"]
```

## Layout

```
pipeline/
├── lake/            data platform: ingest (per source) → bronze, clean → silver (bitemporal), as-of reads,
│                    catalog.yaml, legacy backfill, export_legacy (bridge silver → data/long for research/)
├── forecasters/     one module per target (load, solar, wind, price): features → predict(day)
├── steps/           qa.py (QA gate), score.py (scores from silver truth → data/gold/scores)
├── schedule/        launchd plists + install.sh (not installed by default)
├── challenges.yaml  deadlines + information sets per challenge;  qa_rules.yaml  QA thresholds
├── daily.py         ingest → export → predict → qa → report, one manifest per run (data/gold/runs/<D>/)
├── submit.py        manual submit of QA-passed stored forecasts, asks [y/N], records data/gold/submissions
├── report.py        daily review report (md + png) per run
├── scheduler.py     catch-up runs before each deadline (− 45 min), for launchd
├── forecast_store.py  model_registry.py  features.py  manifest.py  infoset.py  challenges.py
├── tests/           pytest suite (python -m pytest from the repo root)
├── run.py  submit_saved.py  score.py      old daily routine (until the cutover)
└── artifacts/ payloads/ scores/ logs/     outputs of the old routine (git-ignored)
```

## Rules

- **Reuse research code, don't copy it.** Forecasters import feature and model code from `research/`
  so training and serving compute features identically (avoids training–serving skew).
- **Dry run first.** Build and save payloads, score them against actuals for a few days, submit only when
  live scores match the backtest.
- **Only `custom_model.py` touches the starter repo.** It stays a thin dispatcher into `pipeline/`.

## Targets and deadlines

| Target | Challenges (point / quantile / ensemble) | Model (from research) | Deadline |
|---|---|---|---|
| Total load | 20 / 22 / 24 | load 16 Chronos adaptive | 18:00 D−1 |
| Solar | 4 / 10 / 16 | solar 10a physics + NN residual | 18:00 D−1 |
| Wind onshore | 6 / 12 / 18 | wind 09 + residual load | 18:00 D−1 |
| Wind offshore | 64 / 65 / 66 | wind 09 + residual load | 18:00 D−1 |
| Day-ahead price | 2 / 8 / 14 | price 05 Chronos + MLP residual | 12:00 D−1 |

## Running it

New pipeline (side by side with the old routine until the cutover; never submits on its own):

```bash
PY=energy-arena-participate/.venv/bin/python                  # from the repo root
$PY -m pipeline.daily --date 2026-12-30                       # ingest → export → predict → QA → report
$PY -m pipeline.daily --date 2026-12-30 --targets price --no-ingest
$PY -m pipeline.submit --date 2026-12-30                      # summary table, then "Submit these N forecasts? [y/N]"
$PY -m pipeline.steps.score                                   # score all stored forecasts with complete truth
$PY -m pipeline.report --date 2026-12-30                      # data/gold/runs/2026-12-30/report.md
sh pipeline/schedule/install.sh                               # optional: launchd 09:30 (price) + 13:00 (rest)
```

Old routine (dry run by default):

```bash
cd pipeline
../energy-arena-participate/.venv/bin/python run.py load solar wind      # ~17:00, targets of the 18:00 deadline
../energy-arena-participate/.venv/bin/python run.py price                # ~11:00, 12:00 deadline (target = D+1 of the others)
../energy-arena-participate/.venv/bin/python run.py load --date 2026-12-28 --no_refresh   # local re-test, cached data
../energy-arena-participate/.venv/bin/python score.py --refresh          # score saved payloads once actuals exist
```

Sending: `python submit_saved.py 2026-12-29` submits the SAVED payloads of that day (exactly what was reviewed;
checks open target + deadline). `run.py --submit` instead recomputes and sends in one go. Single forecasters can be run on
their own, e.g. `python forecasters/solar.py 2026-12-28`.

## How a run works

```mermaid
flowchart TB
    RUN["run.py (per challenge)"] --> SB["starter: build_payload<br/>(anchoring, 96 slots)"]
    SB --> SHIM["custom_model.py → dispatch.py"]
    SHIM -->|"own process per target"| L["forecasters/load.py<br/>ENTSO-E load, temperature"]
    SHIM --> S["forecasters/solar.py<br/>weather archives → pvlib physics → 10a net"]
    SHIM --> W["forecasters/wind.py onshore|offshore<br/>weather → windphys → 09+RL net"]
    SHIM --> P["forecasters/price.py<br/>solar+wind prepare (06:00 cutoff), prices,<br/>fuel, outages, neighbours → Chronos + MLP"]
    S -. "solar caches (ghi, P_phys)" .-> W
    L & S & W & P --> PAY["payloads/D/cNN_target.json"]
    PAY --> SC["score.py → scores/scores.csv"]
```

- Every forecaster first refreshes its raw data incrementally (only the last few days) and rebuilds the research
  caches (`research/*/cache`), then trains on all days ≤ D−2 (≤ D−1 for price) and predicts D.
  Stamps in `artifacts/prepared/` prevent doing the refresh twice within 3 h (e.g. onshore + offshore).
- Weather cutoff: 18:00 targets use day1 forecasts for hours ≤ 14:00 (default caches), price uses ≤ 06:00
  (`*_wx6` caches, `WX_DAY1_LAST=6`), exactly as in the backtests.
- Chronos tables (load, price) are kept in `artifacts/load|price/` (seeded from the research cache; only new
  days are computed). Solar / wind nets train in ~30 s per seed set, so they are retrained on every run.

## Known gaps / caveats

- Only point forecasts; quantile / ensemble challenges are rejected by `dispatch.py` on purpose.
- Load: temperature for D−1, D is a forecast here (backtest used actuals → expect ≈ +45 MW RMSE).
- Price outages: REMIT API serves latest message versions (as in the backtest). Price inputs need the ENTSO-E
  load forecast for D, published ≤ 10:00 on D−1 → run price after 10:00.
- Capacity proxies from ENTSO-E per year end in 2026 (solar/wind `F["cap"]`, not used by the chosen models;
  MaStR capacities are used instead). Refresh the MaStR snapshot (`data/mastr/`) every few weeks.
