"""
Run one wind method:   cd research/wind && ../../energy-arena-participate/.venv/bin/python run.py onshore 01_ridge
Code in methods/mNN_*.py, outputs (forecasts.csv, summary.json, plots, run.log) in <kind>/<method>/.
"""
import importlib.util, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE))
import common as C

METHODS = {"00_naive": "m00_naive", "01_ridge": "m01_ridge", "02_kalman": "m02_kalman", "03_gbdt": "m03_gbdt",
           "04_mlp": "m04_mlp", "05_chronos": "m05_chronos", "06_chronos_mlp": "m06_chronos_mlp",
           "07_ensemble": "m07_ensemble", "ref_tso": "ref_tso", "09_phys_resid": "m09_phys_resid", "09_phys_resid_rl": "m09_phys_resid", "09_phys_resid_rlown": "m09_phys_resid"}

if __name__ == "__main__":
    kind, method = sys.argv[1], sys.argv[2]
    s = importlib.util.spec_from_file_location(METHODS[method], HERE / "methods" / f"{METHODS[method]}.py")
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    m.main(kind, C.out_dir(kind, method))
