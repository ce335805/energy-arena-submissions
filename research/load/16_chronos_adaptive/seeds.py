"""
Load-winner check: is "2 years hourly Chronos + spline + correction" (16) really better than 13, beyond seed noise?

    python seeds.py ridge          16 u24/728d + ridge: α grid on val, best α on test (deterministic)
    python seeds.py 13  [N]        13 (15-min, 91 d, hdd_hol) + MLP α=0.01   — N repeats (default 10)
    python seeds.py 16  [N]        16 (hourly, 728 d)        + MLP α=1.0     — N repeats

A repeat = the production configuration (ensemble of m13.SEEDS=3 MLPs) with seeds {3r, 3r+1, 3r+2};
r = 0 reproduces the original runs. Uses only cached Chronos tables. Output: seeds/<job>.csv
"""
from __future__ import annotations
import sys, time
import pandas as pd

sys.argv, _args = sys.argv[:1], sys.argv[1:]          # model.py parses nothing at import, but keep argv clean
import model as m16                                    # noqa: E402  (loads m13 with COVSET = hdd_hol)
from shared import protocol                           # noqa: E402

m13 = m16.m13
OUT = m16.HERE / "seeds"; OUT.mkdir(exist_ok=True)
_MLP = m13.MLPRegressor


def with_offset(r: int):
    """Runtime patch: shift MLP seeds by 3r (no edits to 13's code)."""
    m13.MLPRegressor = lambda **kw: _MLP(**{**kw, "random_state": kw["random_state"] + m13.SEEDS * r})


def scores(F, Yd, B, kind, alpha) -> dict:
    v, per = protocol.val_long(lambda: m13.make_model(F, B, kind, alpha), Yd)
    t = protocol.score(lambda: m13.make_model(F, B, kind, alpha), Yd, protocol.TEST)
    return {"val_long": v, **per, "test": t}


if __name__ == "__main__":
    job = _args[0]; N = int(_args[1]) if len(_args) > 1 else 10
    F, Yd = protocol.load_features()
    if job == "13":
        B, kind, alpha = m13.base_table(F, "chronos-3-small"), "mlp", 1e-2
    else:
        T = m16.base_table(F, "u24", 728, list(range(m13.FIRST_DAY, len(F["days"]))), "chronos-3-small")
        B, kind, alpha = m16.base_matrix(F, T, "u24"), "mlp", 1.0
    rows = []
    if job == "ridge":
        for a in [1, 10, 100]:
            v, per = protocol.val_long(lambda: m13.make_model(F, B, "ridge", a), Yd)
            rows.append({"alpha": a, "val_long": v, **per}); print(rows[-1], flush=True)
        G = pd.DataFrame(rows).sort_values("val_long"); a = float(G.alpha.iloc[0])
        G["test"] = float("nan")
        G.loc[G.alpha == a, "test"] = protocol.score(lambda: m13.make_model(F, B, "ridge", a), Yd, protocol.TEST)
        print(G.round(0).to_string(index=False)); G.to_csv(OUT / "16_ridge.csv", index=False)
        sys.exit(0)
    for r in range(N):
        t0 = time.time(); with_offset(r)
        rows.append({"repeat": r, **scores(F, Yd, B, kind, alpha)})
        print({k: round(x) for k, x in rows[-1].items()}, f"{time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(OUT / f"{job}_mlp.csv", index=False)
