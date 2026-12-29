"""
Run one price method:   cd research/price && ../../energy-arena-participate/.venv/bin/python run.py 02_lear
Code in methods/mNN_*.py, outputs (forecasts.csv, summary.json, plots) in price/<method>/.
"""
import importlib.util, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
import common as C  # noqa: F401  (sets WX_DAY1_LAST before anything imports weather_forecast)

METHODS = {"01_naive": "m01_naive", "02_lear": "m02_lear", "02_lear_plus": "m02_lear", "03_gbdt": "m03_gbdt",
           "03_gbdt_plus": "m03_gbdt", "04_chronos": "m04_chronos", "05_chronos_mlp": "m05_chronos_mlp",
           "04_chronos_ownload": "m04_chronos", "05_chronos_mlp_ownload": "m05_chronos_mlp"}   # PRICE_LOAD=own

if __name__ == "__main__":
    method = sys.argv[1]
    assert method.endswith("_ownload") == (C.LOAD_SRC == "own"), "use PRICE_LOAD=own exactly for the *_ownload methods"
    s = importlib.util.spec_from_file_location(METHODS[method], HERE / "methods" / f"{METHODS[method]}.py")
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    m.main(HERE / method)
