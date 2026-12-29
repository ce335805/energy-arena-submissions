"""Golden snapshots of the research loaders, taken BEFORE they move from data/long CSVs to the lake.

The bridge (export_legacy) writes silver into a temp dir in the old file formats; every loader is then pointed at
that dir and called offline. The pickles are the parity gate of the lake migration: the lake readers must return
exactly these frames. Hand-patched values in data/long are deliberately not part of the goldens.

    python -m pipeline.tests.parity.snapshot          → data/cache/parity/<key>.pkl + manifest.json
"""
from __future__ import annotations
import contextlib
import importlib.util
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable

import pandas as pd

from pipeline.lake import paths

ROOT = paths.ROOT
RESEARCH = ROOT / "research"
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))

from shared import entsoe_data, history, market_data, own_load, smard_gen  # noqa: E402
from shared import weather_forecast as wf                                  # noqa: E402

OWN_LOAD_DAYS = pd.date_range("2019-01-01", "2026-12-31")


def _no_backfill(fn):
    """The TSO load forecast starts after 2018-10-04, so _year_loop would try a network backfill of the early
    history (rload.py reads the CSV directly for that reason). Golden = the cached file, no backfill."""
    saved = entsoe_data.FIRST_DAY
    entsoe_data.FIRST_DAY = pd.Timestamp("2100-01-01", tz="Europe/Berlin")
    try:
        return fn(refresh=False)
    finally:
        entsoe_data.FIRST_DAY = saved


def _price_csv(name: str) -> Callable[[], pd.Series]:
    def f():
        spec = importlib.util.spec_from_file_location("price_common_snap", RESEARCH / "price" / "common.py")
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        return m._csv(name)
    return f


LOADERS: dict[str, Callable[[], pd.Series | pd.DataFrame]] = {
    # Task 3: load, solar, wind, temperature, calendar
    "history.load_smard_long": lambda: history.load_smard_long(refresh=False),
    "history.load_long": lambda: history.load_long(refresh=False),
    "history.temperature_long": lambda: history.temperature_long(refresh=False),
    "history.holidays": history.holidays,
    "history.school_holidays": history.school_holidays,
    "entsoe_data.load_entsoe": lambda: entsoe_data.load_entsoe(refresh=False),
    "entsoe_data.load_forecast": lambda: _no_backfill(entsoe_data.load_forecast),
    "entsoe_data.solar_entsoe": lambda: entsoe_data.solar_entsoe(refresh=False),
    "entsoe_data.solar_forecast_entsoe": lambda: entsoe_data.solar_forecast_entsoe(refresh=False),
    "entsoe_data.solar_capacity": entsoe_data.solar_capacity,
    "entsoe_data.wind_forecast_entsoe:onshore": lambda: entsoe_data.wind_forecast_entsoe("onshore", refresh=False),
    "entsoe_data.wind_forecast_entsoe:offshore": lambda: entsoe_data.wind_forecast_entsoe("offshore", refresh=False),
    "entsoe_data.wind_capacity:onshore": lambda: entsoe_data.wind_capacity("onshore"),
    "entsoe_data.wind_capacity:offshore": lambda: entsoe_data.wind_capacity("offshore"),
    "smard_gen.series:solar": lambda: smard_gen.series("solar", refresh=False),
    "smard_gen.series:wind_onshore": lambda: smard_gen.series("wind_onshore", refresh=False),
    "smard_gen.series:wind_offshore": lambda: smard_gen.series("wind_offshore", refresh=False),
    # Task 2: own load forecast (m16 base), day × 96
    "own_load.daily": lambda: own_load.daily(OWN_LOAD_DAYS),
    # Task 4: prices, fuel, outages, weather points
    "market_data.fuel": market_data.fuel,
    "market_data.neighbour_prices": market_data.neighbour_prices,
    "market_data.outages:DE_LU": lambda: market_data.outages("DE_LU"),
    "market_data.outages:FR": lambda: market_data.outages("FR"),
    "weather_forecast.load_dayahead": wf.load_dayahead,
    "weather_forecast.load_solar_dayahead": wf.load_solar_dayahead,
    "weather_forecast.load_wind_dayahead:onshore": lambda: wf.load_wind_dayahead("onshore"),
    "weather_forecast.load_wind_dayahead:offshore": lambda: wf.load_wind_dayahead("offshore"),
    "weather_forecast.load_points_dayahead:solar_mastr_grid":
        lambda: wf.load_points_dayahead("solar_mastr_grid", {}, [], wf.SOLAR_START),
    "price.common._csv:da_price_entsoe": _price_csv("da_price_entsoe.csv"),
    "price.common._csv:load_forecast_entsoe": _price_csv("load_forecast_entsoe.csv"),
}

TASK3 = [k for k in LOADERS if k.split(".")[0] in ("history", "entsoe_data", "smard_gen")]
# outages are gated separately (test_outages_cover_legacy_loader): the bridge goldens came from the lossy one-row-
# per-notice silver table; market_data.outages_legacy:<zone>.pkl holds what the old loader read from data/long
TASK4 = [k for k in LOADERS if k.split(".")[0] in ("market_data", "weather_forecast", "price") and "outages" not in k]


def out_dir() -> Path:
    return paths.cache() / "parity"


def golden(key: str):
    return pickle.loads((out_dir() / f"{key}.pkl").read_bytes())


@contextlib.contextmanager
def legacy_dir(tmp: Path):
    """Point every loader's data/long constant at tmp (holds tmp/data/long)."""
    long = tmp / "data" / "long"
    saved = (history.OUT, market_data.OUT, own_load.OUT, os.environ.get("PIPELINE_NO_DOWNLOAD"))
    history.OUT, market_data.OUT = long, long
    own_load.OUT = long / own_load.OUT.name
    os.environ["PIPELINE_NO_DOWNLOAD"] = "1"
    real_spec = importlib.util.spec_from_file_location

    def spec(name, location, *a, **k):          # price/common.py reads ROOT / "data" / "long"
        s = real_spec(name, location, *a, **k)
        if name == "price_common_snap":
            loader = s.loader
            orig = loader.exec_module

            def exec_module(m):
                orig(m); m.ROOT = tmp
            loader.exec_module = exec_module
        return s
    importlib.util.spec_from_file_location = spec
    try:
        yield long
    finally:
        importlib.util.spec_from_file_location = real_spec
        history.OUT, market_data.OUT, own_load.OUT = saved[:3]
        if saved[3] is None:
            os.environ.pop("PIPELINE_NO_DOWNLOAD", None)
        else:
            os.environ["PIPELINE_NO_DOWNLOAD"] = saved[3]


def main() -> None:
    from pipeline.daily import _data_stamp
    from pipeline.lake.export_legacy import export
    out = out_dir(); out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        with legacy_dir(tmp) as long:
            export(out_dir=long)
            # not written by the bridge: calendars (reference snapshots, imported from these originals) and the
            # own load forecast (written by own_load.export, not by the bridge)
            for f in ("holidays.csv", "school_holidays.csv", own_load.OUT.name):
                shutil.copy2(paths.LEGACY / f, long / f)
            for key, fn in LOADERS.items():
                obj = fn()
                (out / f"{key}.pkl").write_bytes(pickle.dumps(obj))
                print(f"  {key:58s} {type(obj).__name__:9s} {getattr(obj, 'shape', '')}", flush=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    (out / "manifest.json").write_text(json.dumps({"commit": commit, "data_stamp": _data_stamp(),
                                                   "taken_at": pd.Timestamp.now(tz="UTC").isoformat(),
                                                   "keys": list(LOADERS)}, indent=1))
    print(f"{len(LOADERS)} goldens → {out}")


if __name__ == "__main__":
    main()
