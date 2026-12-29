"""Diagnostic: empirical fleet power curve (actual / MaStR capacity vs capacity-weighted hub-height wind) against the
physics engine, training period only (before the first validation block). → <kind>/09_phys_resid/physics_curve.png"""
import sys, numpy as np, pandas as pd; sys.path.insert(0, ".")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import common as C, windphys as W
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, kind in zip(axes, ["onshore", "offshore"]):
    F = C.build(kind); D = W.build(kind); cap = D["cap"].values[:, None]
    ve = (D["cube"]["ve"] * D["cap_cell"].values[:, None, :]).sum(-1) / cap
    m = np.asarray(F["days"] < pd.Timestamp(C.protocol.BLOCKS["Xmas/NY"]))[:, None] & np.isfinite(F["Y"].values) & np.isfinite(ve)
    m = np.broadcast_to(m, ve.shape)
    cf_y, cf_p, v = (F["Y"].values / cap)[m], (D["P"].values / cap)[m], ve[m]
    bins = np.arange(0, 22, 1.0); b = np.digitize(v, bins)
    q = pd.DataFrame({"b": bins[b - 1] + .5, "y": cf_y, "p": cf_p}).groupby("b").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    q = q[q.n > 50]
    ax.plot(q.index, q.p, "-o", ms=3, color="#f47230", label="physics (no losses)")
    ax.plot(q.index, q.y, "-o", ms=3, color="#257de0", label="actual SMARD / MaStR cap")
    ax.plot(q.index, q.y / q.p, "--", color="#666666", label="ratio actual / physics")
    ax.set_title(f"{kind}: fleet power curve vs forecast hub-height wind (train period)", loc="left", fontsize=10)
    ax.set_xlabel("cap-weighted forecast v_e at hub height (m/s)"); ax.set_ylim(0, 1.05); ax.grid(alpha=.3); ax.legend(frameon=False, fontsize=8)
    print(kind, q.round(3).to_string())
fig.tight_layout(); fig.savefig("onshore/09_phys_resid/physics_curve.png", dpi=110)
fig.savefig("offshore/09_phys_resid/physics_curve.png", dpi=110)
