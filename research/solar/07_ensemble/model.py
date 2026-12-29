"""
Solar 07 — ensemble: plain average of the two methods (01–06) with the best validation score.

    ŷ_D = ½ (ŷ_D^(a) + ŷ_D^(b))

Why it often helps: if two forecasts have errors e_a, e_b with equal variance σ² and correlation ρ, the average
has error variance σ²(1+ρ)/2 < σ² whenever ρ < 1. Selection uses val_long only, never test.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import common as C

HERE = Path(__file__).parent


def candidates():
    out = {}
    for p in sorted(HERE.parent.glob("0[1-6]_*/summary.json")):
        out[p.parent.name] = json.loads(p.read_text())["val_long"]
    return out


def load_fc(name):
    R = pd.read_csv(HERE.parent / name / "forecasts.csv")
    return {pd.Timestamp(d): g.sort_values("slot").forecast.values for d, g in R.groupby("day")}


if __name__ == "__main__":
    F = C.build(); cand = candidates(); a, b = sorted(cand, key=cand.get)[:2]
    fa, fb = load_fc(a), load_fc(b)
    C.final(f"07 ensemble: mean of {a} + {b}", lambda: (lambda D: (fa[D] + fb[D]) / 2), F, HERE, n_jobs=1,
            extra={"members": [a, b], "member_val_long": [cand[a], cand[b]]})
