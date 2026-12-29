"""
07 — ensemble: plain mean of the two methods (01–06) with the best validation score (selection on val only).
Error variance of the mean of two equally good forecasts with correlation ρ: σ²(1+ρ)/2 < σ² for ρ < 1.
"""
import json
import pandas as pd
import common as C


def main(kind, out):
    F = C.build(kind); root = out.parent
    cand = {p.parent.name: json.loads(p.read_text())["val_long"] for p in sorted(root.glob("0[1-6]_*/summary.json"))}
    a, b = sorted(cand, key=cand.get)[:2]
    fc = {}
    for n in (a, b):
        R = pd.read_csv(root / n / "forecasts.csv"); fc[n] = {pd.Timestamp(d): g.sort_values("slot").forecast.values for d, g in R.groupby("day")}
    C.final(f"07 ensemble: mean of {a} + {b}", lambda: (lambda D: (fc[a][D] + fc[b][D]) / 2), F, out, n_jobs=1,
            extra={"members": [a, b], "member_val_long": [cand[a], cand[b]]})
