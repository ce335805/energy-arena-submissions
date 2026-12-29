"""
Diagnostics for the physical layer → 08_pvphys/diagnostics.png
  (1) installed capacity: ENTSO-E yearly proxy vs MaStR (known at D vs hindsight)
  (2) the weather cells (capacity-weighted centroids, marker area ∝ GW)
  (3) archetype mix (azimuth/tilt classes, share of AC capacity)
  (4) daily energy: P_phys vs actual (raw physics, before any statistical correction)
"""
import sys
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
import common as C
import pvphys

if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    F = C.build(); Ph = pvphys.build(); days = F["days"]
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    a = ax[0, 0]
    a.plot(days, F["cap"].values / 1e3, color="#666666", lw=1.5, label="ENTSO-E yearly proxy (methods 01–07)")
    a.plot(days, Ph["cap_ac_hindsight"].reindex(days) / 1e3, color="#f47230", lw=1.5, label="MaStR, by commissioning date (hindsight)")
    a.plot(days, Ph["cap_ac"].reindex(days) / 1e3, color="#257de0", lw=1.8, label="MaStR, known at D (registered ≤ D−2) → used")
    a.plot(days, Ph["cap_dc"].reindex(days) / 1e3, color="#257de0", lw=1, ls="--", label="MaStR DC (module kWp), known at D")
    a.set_ylabel("GW"); a.set_title("(1) installed PV capacity, DE", loc="left"); a.legend(frameon=False, fontsize=8)
    a = ax[0, 1]; T = Ph["cells"]
    cols = {"S": "#257de0", "W": "#2ca58d", "N": "#f2b134", "E": "#d1495b"}
    a.scatter(T.lon, T.lat, s=T.GW * 60, c=T.region.map(cols), alpha=.6)
    for c, r in T.head(12).iterrows(): a.text(r.lon, r.lat, f"{r.GW:.1f}", fontsize=7, ha="center", va="center")
    a.set_aspect(1 / np.cos(np.radians(51))); a.set_title(f"(2) {len(T)} weather cells, area ∝ GW (colour = region)", loc="left")
    a = ax[1, 0]; s = Ph["arch_share"].head(15)[::-1]  # F: = ground-mounted, R: = roof
    a.barh(s.index, s.values * 100, color="#257de0"); a.set_xlabel("% of AC capacity")
    a.set_title("(3) archetypes F/R : azimuth°/tilt° (F ground, R roof; 180 = south)", loc="left")
    a = ax[1, 1]; M = Ph["M"]
    e_phys = M["P"].reindex(days).sum(1) / 4 / 1e3; e_act = F["Y"].sum(1, min_count=96) / 4 / 1e3
    ok = e_phys.notna() & e_act.notna() & (e_phys > 0)
    a.scatter(e_phys[ok], e_act[ok], s=6, c=days[ok].month, cmap="twilight", alpha=.7)
    lim = max(e_phys[ok].max(), e_act[ok].max()) * 1.05; a.plot([0, lim], [0, lim], color="#999", lw=1)
    g = (e_phys[ok] * e_act[ok]).sum() / (e_phys[ok] ** 2).sum()
    a.set_xlabel("P_phys daily energy (GWh)"); a.set_ylabel("actual (GWh)")
    a.set_title(f"(4) raw physics vs actual, daily energy (best single gain {g:.2f}; colour = month)", loc="left")
    for x in ax.flat:
        for sp in ("top", "right"): x.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(HERE / "diagnostics.png", dpi=110)
    print(f"gain {g:.3f}; corr daily {np.corrcoef(e_phys[ok], e_act[ok])[0, 1]:.4f}")
    yq, pq = F["Y"].values.ravel(), M["P"].reindex(days).values.ravel(); m = np.isfinite(yq) & np.isfinite(pq)
    print(f"corr quarter-hourly {np.corrcoef(yq[m], pq[m])[0, 1]:.4f}")
