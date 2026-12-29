"""Arrow schemas of the silver tables and a validator that casts DataFrames onto them.

timeseries: one row per (series_id, valid_time, known_at). Revisions are new rows with a later known_at.
events:     one row per (event_id, revision, start, end), e.g. ENTSO-E unavailability notices (a notice can list
            several availability periods); known_at = publication time.
"""
from __future__ import annotations
import pandas as pd
import pyarrow as pa

UTC = pa.timestamp("ns", tz="UTC")

TIMESERIES = pa.schema([
    ("series_id", pa.string()),
    ("valid_time", UTC),          # start of the interval the value describes
    ("value", pa.float64()),
    ("known_at", UTC),            # when the value could have been known
    ("source", pa.string()),
    ("ingested_at", UTC),
])

EVENTS = pa.schema([
    ("event_id", pa.string()),
    ("revision", pa.int64()),
    ("zone", pa.string()),
    ("docstatus", pa.string()),
    ("businesstype", pa.string()),
    ("plant_type", pa.string()),
    ("unit_id", pa.string()),
    ("unit", pa.string()),
    ("nominal_mw", pa.float64()),
    ("available_mw", pa.float64()),
    ("start", UTC),
    ("end", UTC),
    ("known_at", UTC),
    ("source", pa.string()),
    ("ingested_at", UTC),
])

SCHEMAS = {"timeseries": TIMESERIES, "events": EVENTS}
# events: one REMIT message (event_id, revision) can list several availability periods → one row per period
KEYS = {"timeseries": ["series_id", "valid_time"], "events": ["event_id", "revision", "start", "end"]}


def validate(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Return df with exactly the schema's columns, in order, cast to its types.
    Raises ValueError for a missing column or a tz-naive timestamp column."""
    sch = SCHEMAS[kind]
    missing = [n for n in sch.names if n not in df.columns]
    if missing:
        raise ValueError(f"{kind}: missing column(s) {missing}")
    out = {}
    for f in sch:
        col = df[f.name]
        if pa.types.is_timestamp(f.type):
            col = pd.to_datetime(col)
            if col.dt.tz is None:
                raise ValueError(f"{kind}: column {f.name} has naive timestamps (must be tz-aware)")
            col = col.dt.tz_convert("UTC").astype("datetime64[ns, UTC]")
        elif pa.types.is_float64(f.type):
            col = pd.to_numeric(col).astype("float64")
        elif pa.types.is_int64(f.type):
            col = pd.to_numeric(col).astype("int64")
        else:
            col = col.astype("string").astype(object)
        out[f.name] = col.to_numpy()
    return pd.DataFrame(out, index=pd.RangeIndex(len(df)))
