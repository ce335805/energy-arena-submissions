"""
Solar overview: collect */summary.json → results.csv, results.md (table) and comparison.png (accuracy + speed).
    cd research/solar && ../../energy-arena-participate/.venv/bin/python compare.py
Skill = 1 − RMSE / RMSE(naive), on the same window (0 = no better than persistence, 1 = perfect).
"""
import json
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).parent
BLOCKS = ["Xmas/NY", "spring", "summer", "autumn"]


def collect() -> pd.DataFrame:
    rows = []
    for p in sorted(HERE.glob("*/summary.json")):
        if p.parent.name.startswith("_"): continue
        s = json.loads(p.read_text()); s["folder"] = p.parent.name; rows.append(s)
    for p in sorted(HERE.glob("*/*/summary.json")):                       # sub-variants (history_only, 08_pvphys/*)
        s = json.loads(p.read_text()); s["folder"] = p.parent.parent.name + "/" + p.parent.name; rows.append(s)
    D = pd.DataFrame(rows).set_index("folder")
    nv = D.loc["00_naive"]
    D["skill_val"] = 1 - D.val_long / nv.val_long; D["skill_test"] = 1 - D.test / nv.test
    own = D.eval_wall_s + D.get("select_s", 0).fillna(0) + pd.to_numeric(D.get("base_total_s", 0), errors="coerce").fillna(0)
    base_ms = 1000 * pd.to_numeric(D.get("base_s_per_day"), errors="coerce").fillna(0)
    own_ms = D.ms_per_day + base_ms
    # methods that reuse other methods' outputs pay for them too (06 needs 05's Chronos base, 07 its members)
    deps = {"06_chronos_mlp": ["05_chronos"]}
    for f in D.index:                                                   # ensembles: pay for their members
        if "members" in D and isinstance(D.loc[f, "members"], list): deps[f] = list(D.loc[f, "members"])
    D["time_s"], D["ms_day"] = own.copy(), own_ms.copy()
    for f in deps:
        if f not in D.index: continue
        full = set(deps[f]) | {d2 for d in deps[f] for d2 in deps.get(d, [])}
        D.loc[f, "time_s"] = own[f] + sum(own[d] for d in full if d != f)
        D.loc[f, "ms_day"] = own_ms[f] + sum(own_ms[d] for d in full if d != f)
    order = [f for f in D.index if f[0].isdigit()] + [f for f in D.index if not f[0].isdigit()]
    return D.loc[sorted(order, key=lambda f: (f.startswith("ref"), f))]


def table(D: pd.DataFrame) -> str:
    hdr = "| method | val_long | Xmas/NY | spring | summer | autumn | test | test R² | skill val / test | total time ¹ | ms / forecast day ² |\n"
    hdr += "|---|---|---|---|---|---|---|---|---|---|---|\n"
    best = D[D.index.str[0].str.isdigit() & ~D.index.str.contains("history")].val_long.idxmin()
    lines = []
    for f, r in D.iterrows():
        name = f"**{f}**" if f == best else f
        lines.append(f"| {name} | {r.val_long:,.0f} | " + " | ".join(f"{r[b]:,.0f}" for b in BLOCKS)
                     + f" | {r.test:,.0f} | {r.test_r2:.3f} | {r.skill_val:+.0%} / {r.skill_test:+.0%} | "
                     + f"{r.time_s:,.0f} s | {r.ms_day:,.0f} |")
    note = ("\n¹ wall clock incl. hyper-parameter selection and (Chronos) the GPU base table; 06/07 include the methods "
            "they build on.  ² compute per forecast day in the evaluation (Chronos: GPU inference 0.47 s/day).\n")
    return hdr + "\n".join(lines) + "\n" + note


def plot(D: pd.DataFrame) -> None:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    D = D.iloc[::-1]; y = np.arange(len(D))
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 0.45 * len(D) + 1.8), gridspec_kw={"width_ratios": [1.6, 1]})
    a.barh(y + .2, D.val_long, height=.38, color="#257de0", label="val_long (4 blocks, 112 d)")
    a.barh(y - .2, D.test, height=.38, color="#f47230", label="test (28 d, Nov/Dec)")
    for yi, v in zip(y, D.val_long): a.text(v, yi + .2, f" {v:,.0f}", va="center", fontsize=8)
    for yi, v in zip(y, D.test): a.text(v, yi - .2, f" {v:,.0f}", va="center", fontsize=8)
    a.set_yticks(y, D.index, fontsize=9); a.set_xlabel("RMSE (MW)"); a.legend(frameon=False, fontsize=8, loc="lower right")
    a.set_title("Solar DE_LU day-ahead: accuracy (lower = better)", loc="left")
    b.barh(y, D.time_s, color="#888888"); b.set_xscale("log"); b.set_yticks(y, [""] * len(D))
    for yi, v in zip(y, D.time_s): b.text(v, yi, f" {v:,.0f} s", va="center", fontsize=8)
    b.set_xlabel("total wall time incl. selection / base table (s, log)"); b.set_title("speed", loc="left")
    for ax in (a, b):
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ax.grid(axis="x", color="#e6e6e6")
    fig.tight_layout(); fig.savefig(HERE / "comparison.png", dpi=120)


if __name__ == "__main__":
    D = collect(); D.to_csv(HERE / "results.csv")
    (HERE / "results.md").write_text(table(D)); plot(D); print(table(D))
