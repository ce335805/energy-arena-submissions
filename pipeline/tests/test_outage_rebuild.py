"""One-off rebuild of silver/outages from bronze (every availability period, not one row per message)."""
import pandas as pd

from pipeline.lake import paths, store
from pipeline.tests.test_store import _two_periods


def _raw(e):
    return pd.DataFrame({"created": e.known_at, "mrid": e.event_id, "revision": e.revision, "docstatus": e.docstatus,
                         "businesstype": e.businesstype, "plant_type": e.plant_type, "production_resource_id": e.unit_id,
                         "production_resource_name": e.unit, "nominal_power": e.nominal_mw, "avail_qty": e.available_mw,
                         "start": e.start, "end": e.end})


def test_rebuild_from_bronze_keeps_periods_and_backs_up_old_table(lake):
    from pipeline.lake.migrations import outage_periods
    e = _two_periods()
    store.append_events("outages", e.iloc[:1])                                  # the lossy old table: one period
    store.write_raw("legacy", "DE_LU_202612", _raw(e), {"file": "outages/DE_LU_202612.parquet"},
                    pd.Timestamp("2026-12-28", tz="UTC"))
    store.write_raw("entsoe", "outages_DE_LU", _raw(e.assign(revision=2)), {}, pd.Timestamp("2026-12-29", tz="UTC"))
    n = outage_periods.rebuild()
    assert n == 4
    t = store.read_table("outages")
    assert len(t) == 4 and set(t.revision) == {1, 2} and (t.zone == "DE_LU").all()
    assert (t[t.revision == 1].source == "legacy").all()
    backups = list((paths.lake() / "cache").glob("silver_outages_before_periods*"))
    assert len(backups) == 1 and (backups[0] / "year=2026" / "part.parquet").exists()
