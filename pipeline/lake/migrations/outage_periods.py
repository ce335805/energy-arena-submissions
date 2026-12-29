"""One-off (2026-12-29): rebuild silver/outages from bronze with one row per availability PERIOD.

The events key used to be (event_id, revision), so the change-only merge kept one of the several (start, end,
available) periods a REMIT notice can list (DE_LU: 22,909 of ~56k rows; up to 10 GW of unavailability missing per
quarter-hour in the price features). Bronze holds every raw fetch (legacy month files + ENTSO-E ingests), so the
table is rebuilt by replaying them, oldest first. The old table is moved to data/cache/, not deleted.

    python -m pipeline.lake.migrations.outage_periods
"""
from __future__ import annotations
import re

import pandas as pd

from .. import paths, store
from ..clean import entsoe as clean_entsoe

LEGACY = re.compile(r"^(?P<zone>DE_LU|FR)_\d{6}$")


def _fetches():
    """(fetched_at, zone, source, raw) of every outage fetch in bronze."""
    out = []
    legacy = paths.bronze() / "legacy"
    for d in sorted(legacy.iterdir()) if legacy.exists() else []:
        m = LEGACY.match(d.name)
        if m:
            out += [(meta["fetched_at"], m["zone"], "legacy", raw) for raw, meta in store.iter_raw("legacy", d.name)]
    ent = paths.bronze() / "entsoe"
    for d in sorted(ent.glob("outages_*")) if ent.exists() else []:
        zone = d.name.removeprefix("outages_")
        out += [(meta["fetched_at"], zone, "entsoe", raw) for raw, meta in store.iter_raw("entsoe", d.name)]
    return sorted(out, key=lambda x: x[0])


def rebuild() -> int:
    table = paths.silver() / "outages"
    if table.exists():
        stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%S")
        backup = paths.cache() / f"silver_outages_before_periods_{stamp}"
        backup.parent.mkdir(parents=True, exist_ok=True)
        table.rename(backup)
    added = 0
    for fetched_at, zone, source, raw in _fetches():
        clean = clean_entsoe.to_clean(f"outages_{zone}", raw.reset_index(drop=True), {"source": source},
                                      pd.Timestamp(fetched_at))
        if len(clean):
            added += store.append_events("outages", clean)
    return added


if __name__ == "__main__":
    from ...locking import lock
    with lock():
        print(f"rebuilt silver/outages: {rebuild():,} rows")
