# data/: the local data lake

Everything in this folder is created by the code and stays local: only this README is in git.
All tables are Parquet files, partitioned by year (`year=YYYY/part.parquet`). All timestamps are UTC.

| Layer | What it holds | Rebuildable? | Written by |
|---|---|---|---|
| `bronze/` | API responses exactly as received (`bronze/<source>/<dataset>/date=YYYY-MM-DD/<HHMMSS>.parquet` + `.json` with request metadata), append-only, never edited | **no**: back it up | `pipeline/lake` (ingest) |
| `silver/` | clean, deduplicated tables (`silver/<table>/`) and reference snapshots (`silver/reference/<name>/`) | yes, from bronze | `pipeline/lake` (clean) |
| `gold/` | features, forecasts, submissions, scores, run manifests | yes (features), partly (forecasts are records of what ran) | `pipeline` |
| `models/` | versioned model artifacts (`models/<target>/<model_id>/<trained_until>/`) | yes, by retraining | `pipeline/train.py` (planned) |
| `cache/` | disposable intermediates (e.g. Chronos per-day tables) | yes | forecasters |

## Two time axes

Every silver time-series row has

- `valid_time`: the interval the value describes (start of the interval), and
- `known_at`: when the value could have been known (fetch time, publication time, or forecast issue time).

Reading "as of" a cutoff (`known_at ≤ cutoff`, latest per `valid_time`) reproduces exactly what was known at a
submission deadline. Revised values are added as new rows, so nothing is ever overwritten.

## Outside the layers

`mastr/` and `geonames/` (reference inputs for the solar/wind physics) and the two top-level files
`smard_load_de_lu.csv` / `temperature_de.csv` (read only by the early load models 00–04) predate the lake.
Everything else, research included, reads silver.
