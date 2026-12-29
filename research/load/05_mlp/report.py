"""Grid plot + headline backtest (variant picked by VALIDATION rmse, not test)."""
import sys, importlib.util
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
spec = importlib.util.spec_from_file_location("m", Path(__file__).with_name("model.py"))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
from shared.plotting import style  # noqa

R = pd.read_csv(m.HERE / "results.csv")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for a, col, t in zip(ax, ["val_rmse", "test_rmse"], ["VALIDATION (28 d before test)", "TEST (same 28 d as models 01–04)"]):
    P = R.pivot(index="variant", columns="start", values=col)[list(m.STARTS)]
    im = a.imshow(P.values, cmap="viridis_r", vmin=1400, vmax=3500, aspect="auto")
    a.set_xticks(range(4)); a.set_xticklabels(P.columns); a.set_yticks(range(4)); a.set_yticklabels(P.index); a.set_title(t, fontsize=10)
    for i in range(4):
        for j in range(4):
            a.text(j, i, f"{P.values[i,j]:,.0f}", ha="center", va="center", color="w" if P.values[i,j] > 2400 else "k", fontsize=9)
    a.set_xlabel("training start")
plt.colorbar(im, ax=ax, label="RMSE [MW]", shrink=.85); plt.savefig(m.HERE / "grid.png", dpi=130, bbox_inches="tight")

best = R.loc[R.val_rmse.idxmin()]
print("picked by validation:", best.variant, best.start, f"val {best.val_rmse:.0f}")
g, dl = m.VARIANTS[best.variant]
F = m.features.build(); Yd = F["Y"].copy(); Yd.index = Yd.index.date
fc = m.make_forecaster(F, g, m.STARTS[best.start], dl)
m.run(fc, f"05 MLP {best.variant} [{best.start}]", m.HERE, Y=Yd, test_days=m.TEST)
