"""
Wind physics engine (deterministic, nothing fitted to generation data) — the wind analogue of solar/08_pvphys.

Fleet   MaStR EinheitenWind (shared/mastr.parse_wind): every turbine with kW, hub height h, rotor diameter D,
        commissioning / registration / decommissioning dates, coordinates. Each turbine is assigned to the nearest
        existing weather point (wind/common: 23 onshore, 7 offshore) = "cell", and to one of 16 classes
        (4 hub-height × 4 specific-power bins). Capacity known at D: commissioned ≤ D, registered ≤ D−2, not stopped.

Physics per cell c, class k, quarter-hour t (weather = archived day-ahead forecast at the cell's point):
    shear exponent   α   = clip( ln(v100 / v10) / ln 10 , 0, 0.6 )           (stable night air → large α)
    hub-height wind  v_h = v100 · (h_k / 100)^α                                (power law)
    air density      ρ   = 1.225 · 288.15 / (T + 273.15) · exp(−h_k / 8434)    (ideal gas + barometric)
    equivalent wind  v_e = v_h · (ρ / 1.225)^(1/3)                             (IEC density correction)
    power curve      cf  = min( ½ · 1.225 · Cp · v_e³ / SP_k , 1 ),  v_e ≥ 3 m/s;  storm ramp-down 25 → 30 m/s
                     SP_k = specific power (W per m² rotor area), Cp = 0.45; smoothed with N(0, 1 m/s) for the
                     spread of sites and turbines inside a cell
    P_c(t)           = Σ_k cap_ck(D) · cf_k(t)        MW
No wake losses, availability, curtailment or noise/bat shutdowns: those are left to the learned layer.

Output: wind/<kind>/cache/phys.pkl  {cube: {name: (days, 96, cells)}, cap_cell, mix, names, cells, P, cap}
Run:    python windphys.py onshore|offshore [--refresh]   (from research/wind)
"""
import pickle, sys, time
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import numpy as np, pandas as pd
import common as C
from shared import mastr, weather_forecast as wf

HUB_BINS, SP_BINS = [0, 90, 120, 145, 1e9], [0, 280, 340, 420, 1e9]
import os
CP = 0.45
SIGMA_V = float(os.environ.get("WIND_SIGMA", 1.0))   # m/s, smoothing of the power curve (chosen on validation)
SITE = {"onshore": "Windenergie an Land", "offshore": "Windenergie auf See"}


def curve_table(sp: float) -> tuple[np.ndarray, np.ndarray]:
    """Normalised power curve for specific power sp (W/m²), Gaussian-smoothed, on a v grid 0 … 45 m/s."""
    v = np.arange(0, 45, .05)
    cf = np.minimum(.5 * 1.225 * CP * v ** 3 / sp, 1.0) * (v >= 3) * np.clip((30 - v) / 5, 0, 1)
    k = np.arange(-4 * SIGMA_V, 4 * SIGMA_V + 1e-9, .05); g = np.exp(-.5 * (k / SIGMA_V) ** 2); g /= g.sum()
    return v, np.convolve(np.pad(cf, len(k) // 2, mode="edge"), g, mode="valid")[:len(v)]


def turbines(kind: str) -> pd.DataFrame:
    U = mastr.parse_wind()
    U = U[(U.site == SITE[kind]) & U.start.notna() & U.lat.notna() & (U.kw > 0) & (U.status != "In Planung")].copy()
    U = U[~(U.status.str.lower().str.startswith("endgültig") & U.stop.isna())]
    kwb = pd.cut(U.kw, [0, 1000, 2000, 3000, 4000, 6000, 1e9])                     # fill missing geometry
    for c in ["hub", "rotor"]:
        U.loc[U[c] <= 10, c] = np.nan
        U[c] = U[c].fillna(U.groupby(kwb, observed=True)[c].transform("median"))
    U["sp"] = U.kw * 1000 / (np.pi * (U.rotor / 2) ** 2)
    U["hb"] = pd.cut(U.hub, HUB_BINS, labels=False); U["sb"] = pd.cut(U.sp, SP_BINS, labels=False)
    U["cls"] = (U.hb * 4 + U.sb).astype(int)
    import cells
    pts = cells.points(kind); P = np.array([(v[0], v[1]) for v in pts.values()])
    d2 = ((U.lat.values[:, None] - P[:, 0]) ** 2 + ((U.lon.values[:, None] - P[:, 1]) * np.cos(np.radians(51))) ** 2)
    U["cell"] = d2.argmin(1)
    return U


def capacity(U: pd.DataFrame, days: pd.DatetimeIndex, key: list[str], n_key: int) -> np.ndarray:
    """MW per (day, key) known at D: on = max(start, reg + 2 d), off = stop. Returns (days, n_key)."""
    on = pd.concat([U.start, U.reg + pd.Timedelta(days=2)], axis=1).max(axis=1).dt.normalize()
    idx = U[key].values if len(key) == 1 else (U[key[0]] * 16 + U[key[1]]).values
    ev = pd.concat([pd.DataFrame({"d": on.clip(lower=days[0]), "i": idx.ravel(), "mw": U.kw / 1e3}),
                    pd.DataFrame({"d": U.stop.dt.normalize(), "i": idx.ravel(), "mw": -U.kw / 1e3}).dropna()])
    T = ev.pivot_table(index="d", columns="i", values="mw", aggfunc="sum").reindex(columns=range(n_key), fill_value=0)
    T = T.reindex(T.index.union(days), fill_value=0).fillna(0).cumsum().reindex(days)
    return np.maximum(T.values, 0)


def build(kind: str, refresh: bool = False) -> dict:
    import cells
    p = HERE / kind / "cache" / f"phys_s{SIGMA_V:g}{cells.suffix(kind)}{wf.wx_suffix()}.pkl"
    if p.exists() and not refresh:
        return pickle.loads(p.read_bytes())
    t0 = time.time(); F = C.build(kind); days = F["days"]; names = list(cells.points(kind)); m = len(names)
    U = turbines(kind)
    cap_ck = capacity(U, days, ["cell", "cls"], m * 16).reshape(len(days), m, 16)              # (days, cells, 16)
    cap_cell = cap_ck.sum(-1)
    cls = U.groupby("cls").apply(lambda g: pd.Series({"hub": np.average(g.hub, weights=g.kw),
                                                     "sp": np.average(g.sp, weights=g.kw)}), include_groups=False)
    cls = cls.reindex(range(16))
    hub_def = np.array([75, 105, 132, 160]); sp_def = np.array([250, 310, 380, 450])
    cls["hub"] = cls.hub.fillna(pd.Series(hub_def[np.arange(16) // 4])); cls["sp"] = cls.sp.fillna(pd.Series(sp_def[np.arange(16) % 4]))
    # weather cube per point (same blend / interpolation as common.build)
    B = wf.blend(cells.weather(kind), wf.WIND_VARS, names)
    B = B[B.index >= pd.Timestamp(wf.WIND_START, tz="UTC")]
    qidx = pd.date_range(B.index[0], B.index[-1], freq="15min")
    def cube(a):
        return np.stack([C._matrix(a[:, j], qidx).reindex(days).values for j in range(m)], -1)   # (days, 96, cells)
    get = lambda v: B[[f"{v}|{n}" for n in names]]
    v100, v10 = cube(C._quarters(get("wind_speed_100m"), qidx)), cube(C._quarters(get("wind_speed_10m"), qidx))
    gust, T = cube(C._quarters(get("wind_gusts_10m"), qidx)), cube(C._quarters(get("temperature_2m"), qidx))
    dr = np.radians(get("wind_direction_100m").values); sp_ = get("wind_speed_100m").values
    u = cube(C._quarters(pd.DataFrame(-sp_ * np.sin(dr), index=B.index), qidx))
    vv = cube(C._quarters(pd.DataFrame(-sp_ * np.cos(dr), index=B.index), qidx))
    alpha = np.clip(np.log(np.maximum(v100, .5) / np.maximum(v10, .5)) / np.log(10), 0, .6)
    P = np.zeros_like(v100); ve_w = np.zeros_like(v100); rho_w = np.zeros_like(v100)
    for k in range(16):
        h, sp = cls.hub[k], cls.sp[k]; vg, tab = curve_table(sp)
        rho = 1.225 * 288.15 / (T + 273.15) * np.exp(-h / 8434)
        ve = v100 * (h / 100) ** alpha * (rho / 1.225) ** (1 / 3)
        ck = cap_ck[:, None, :, k]                                                              # (days, 1, cells)
        P += ck * np.interp(np.nan_to_num(ve), vg, tab); ve_w += ck * ve; rho_w += ck * rho
    capq = np.maximum(cap_cell, 1e-3)[:, None, :]
    mix = cap_ck / np.maximum(cap_cell, 1e-3)[..., None]
    flags = np.stack([capacity(U[U[f] == 1], days, ["cell"], m) / np.maximum(cap_cell, 1e-3)
                      for f in ["noise_night", "animal"]], -1)
    D = {"cube": {"v100": v100, "v10": v10, "gust": gust, "temp": T, "u": u, "v": vv, "alpha": alpha,
                  "ve": ve_w / capq, "rho": rho_w / capq, "P": P},
         "cap_cell": pd.DataFrame(cap_cell, index=days, columns=names),
         "mix": np.concatenate([mix, flags], -1).astype(np.float32), "names": names,
         "classes": cls, "P": pd.DataFrame(P.sum(-1), index=days), "cap": pd.Series(cap_cell.sum(1), index=days)}
    p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(pickle.dumps(D))
    print(f"{kind} physics: {len(U):,} turbines, {m} cells, cap {cap_cell.sum(1)[0]:.0f} → {cap_cell.sum(1)[-1]:.0f} MW "
          f"({time.time() - t0:.0f} s)", flush=True)
    return D


if __name__ == "__main__":
    kind = sys.argv[1]; D = build(kind, refresh="--refresh" in sys.argv); F = C.build(kind)
    y, ph = F["Y"].values, D["P"].values; ok = np.isfinite(y) & np.isfinite(ph)
    g = (ph[ok] * y[ok]).sum() / (ph[ok] ** 2).sum()
    print(f"single gain {g:.3f}  corr qh {np.corrcoef(ph[ok], y[ok])[0, 1]:.4f}  "
          f"corr old pc12·cap {np.corrcoef((F['pc12'].values * F['cap'].values[:, None])[ok], y[ok])[0, 1]:.4f}")
    print(D["classes"].round(0).T)
    print("MaStR cap vs ENTSO-E proxy:", D["cap"].iloc[[0, 300, 600, -1]].round(0).values, F["cap"].iloc[[0, 300, 600, -1]].round(0).values)
