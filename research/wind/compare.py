"""
Wind overview (both kinds): <kind>/*/summary.json → <kind>/results.csv, <kind>/results.md, <kind>/comparison.png
and overview.png (onshore vs offshore, relative RMSE).
    cd research/wind && ../../energy-arena-participate/.venv/bin/python compare.py
Skill = 1 − RMSE / RMSE(naive) on the same window. nRMSE = RMSE / mean actual generation (validation).
"""
import json
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).parent
BLOCKS = ["Xmas/NY", "spring", "summer", "autumn"]
KINDS = ["onshore", "offshore"]


def collect(kind) -> pd.DataFrame:
    root = HERE / kind; rows = []
    for p in sorted(root.glob("*/summary.json")):
        s = json.loads(p.read_text()); s["folder"] = p.parent.name; rows.append(s)
    for p in sorted(root.glob("*/history_only/summary.json")):
        s = json.loads(p.read_text()); s["folder"] = p.parent.parent.name + "/history_only"; rows.append(s)
    D = pd.DataFrame(rows).set_index("folder"); nv = D.loc["00_naive"]
    D["skill_val"] = 1 - D.val_long / nv.val_long; D["skill_test"] = 1 - D.test / nv.test
    D["nrmse_val"] = D.val_long / D.mean_actual_val
    own = D.eval_wall_s + D.get("select_s", 0).fillna(0) + pd.to_numeric(D.get("base_total_s", 0), errors="coerce").fillna(0)
    own_ms = D.ms_per_day + 1000 * pd.to_numeric(D.get("base_s_per_day"), errors="coerce").fillna(0)
    deps = {"06_chronos_mlp": ["05_chronos"]}
    if "07_ensemble" in D.index: deps["07_ensemble"] = list(D.loc["07_ensemble", "members"])
    D["time_s"], D["ms_day"] = own.copy(), own_ms.copy()
    for f in ["06_chronos_mlp", "07_ensemble"]:
        if f not in D.index: continue
        full = set(deps[f]) | {d2 for d in deps[f] for d2 in deps.get(d, [])}
        D.loc[f, "time_s"] = own[f] + sum(own[d] for d in full if d != f and d in own)
        D.loc[f, "ms_day"] = own_ms[f] + sum(own_ms[d] for d in full if d != f and d in own_ms)
    return D.loc[sorted(D.index, key=lambda f: (f.startswith("ref"), f))]


def table(D: pd.DataFrame, kind: str) -> str:
    hdr = (f"**Wind {kind} DE_LU** (mean actual on val: {D.mean_actual_val.iloc[0]:,.0f} MW)\n\n"
           "| method | val_long | Xmas/NY | spring | summer | autumn | test | R² val / test | nRMSE val | skill val / test | total time ¹ | ms / day ² |\n"
           "|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    best = D[D.index.str[0].str.isdigit() & ~D.index.str.contains("history")].val_long.idxmin()
    lines = []
    for f, r in D.iterrows():
        name = f"**{f}**" if f == best else f
        lines.append(f"| {name} | {r.val_long:,.0f} | " + " | ".join(f"{r[b]:,.0f}" for b in BLOCKS)
                     + f" | {r.test:,.0f} | {r.val_r2:.3f} / {r.test_r2:.3f} | {r.nrmse_val:.0%} | {r.skill_val:+.0%} / {r.skill_test:+.0%} | "
                     + f"{r.time_s:,.0f} s | {r.ms_day:,.0f} |")
    note = ("\n¹ wall clock incl. hyper-parameter selection and (Chronos) the GPU base table; 06/07 include the methods "
            "they build on.  ² compute per forecast day in the evaluation (Chronos incl. GPU inference).\n")
    return hdr + "\n".join(lines) + "\n" + note


def plot(D: pd.DataFrame, kind: str) -> None:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    D = D.iloc[::-1]; y = np.arange(len(D))
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 0.45 * len(D) + 1.8), gridspec_kw={"width_ratios": [1.6, 1]})
    a.barh(y + .2, D.val_long, height=.38, color="#257de0", label="val_long (4 blocks, 112 d)")
    a.barh(y - .2, D.test, height=.38, color="#f47230", label="test (28 d, Nov/Dec)")
    for yi, v in zip(y, D.val_long): a.text(v, yi + .2, f" {v:,.0f}", va="center", fontsize=8)
    for yi, v in zip(y, D.test): a.text(v, yi - .2, f" {v:,.0f}", va="center", fontsize=8)
    a.set_yticks(y, D.index, fontsize=9); a.set_xlabel("RMSE (MW)"); a.legend(frameon=False, fontsize=8, loc="lower right")
    a.set_title(f"Wind {kind} DE_LU day-ahead: accuracy (lower = better)", loc="left")
    b.barh(y, D.time_s.clip(lower=.5), color="#888888"); b.set_xscale("log"); b.set_yticks(y, [""] * len(D))
    for yi, v in zip(y, D.time_s): b.text(max(v, .5), yi, f" {v:,.0f} s", va="center", fontsize=8)
    b.set_xlabel("total wall time incl. selection / base table (s, log)"); b.set_title("speed", loc="left")
    for ax in (a, b):
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ax.grid(axis="x", color="#e6e6e6")
    fig.tight_layout(); fig.savefig(HERE / kind / "comparison.png", dpi=120); plt.close(fig)


def overview(Ds: dict) -> None:
    """Both kinds side by side in relative terms (nRMSE on validation), so 60 GW and 9 GW fleets compare."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    idx = [f for f in Ds["onshore"].index if f in Ds["offshore"].index][::-1]; y = np.arange(len(idx))
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(idx) + 1.8))
    for off, (k, col) in zip([.2, -.2], [("onshore", "#257de0"), ("offshore", "#2ca58d")]):
        v = Ds[k].loc[idx].nrmse_val * 100
        ax.barh(y + off, v, height=.38, color=col, label=f"{k} (mean {Ds[k].mean_actual_val.iloc[0] / 1000:.1f} GW)")
        for yi, vi in zip(y, v): ax.text(vi, yi + off, f" {vi:.0f} %", va="center", fontsize=8)
    ax.set_yticks(y, idx, fontsize=9); ax.set_xlabel("validation RMSE / mean generation (%)")
    ax.set_title("Wind DE_LU: relative error, onshore vs offshore (lower = better)", loc="left"); ax.legend(frameon=False, fontsize=9)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6"); fig.tight_layout(); fig.savefig(HERE / "overview.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    Ds, md = {}, ""
    for k in KINDS:
        if not (HERE / k / "00_naive" / "summary.json").exists(): continue
        D = collect(k); Ds[k] = D; D.to_csv(HERE / k / "results.csv"); t = table(D, k)
        (HERE / k / "results.md").write_text(t); plot(D, k); md += t + "\n"
    if len(Ds) == 2: overview(Ds)
    (HERE / "results.md").write_text(md); print(md)
