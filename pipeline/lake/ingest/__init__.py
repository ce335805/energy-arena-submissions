"""Ingest modules, one per source. Contract:

    DATASETS: dict[str, dict]   dataset name → spec, at least {"window": (days_back, days_ahead)}
    fetch(dataset, start: date, end: date) -> (DataFrame, meta: dict)
        exactly one request window, no parsing beyond "response → DataFrame"; meta = url + params (secrets
        are stripped by the store)

The matching cleaner lives in pipeline/lake/clean/<source>.py:

    to_clean(dataset, raw_df, meta, fetched_at) -> DataFrame in the timeseries or events schema
"""
