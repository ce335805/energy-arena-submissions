"""Collect price/<method>/summary.json → results.csv / results.md and comparison.png (RMSE per window)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent
SETS = ["Xmas/NY", "spring", "summer", "autumn", "val_long", "test"]

rows = []
for p in sorted(HERE.glob("*/summary.json")):
    s = json.loads(p.read_text()); rows.append({"folder": p.parent.name, "method": s["method"], **{k: s.get(k) for k in SETS},
                                                 "val_mae": s.get("val_mae"), "test_mae": s.get("test_mae"), "test_bias": s.get("test_bias")})
R = pd.DataFrame(rows).sort_values("val_long"); R.to_csv(HERE / "results.csv", index=False)
T = R.drop(columns="method").round(1)
md = ["| " + " | ".join(T.columns) + " |", "|" + "---|" * len(T.columns)] + ["| " + " | ".join(map(str, r)) + " |" for r in T.values]
(HERE / "results.md").write_text("\n".join(md) + "\n")
print(R.drop(columns="method").round(1).to_string(index=False))

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(13, 4.5)); w = .8 / len(R); x = np.arange(len(SETS))
cols = plt.cm.viridis(np.linspace(.05, .9, len(R)))
for j, (_, r) in enumerate(R.iterrows()):
    ax.bar(x + j * w, [r[s] for s in SETS], w, color=cols[j], label=r.folder)
ax.set_xticks(x + .4 - w / 2, SETS); ax.set_ylabel("RMSE €/MWh"); ax.legend(frameon=False, fontsize=8, ncol=4)
ax.set_title("DE-LU day-ahead price: RMSE per window (lower is better)", loc="left")
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(HERE / "comparison.png", dpi=110)
