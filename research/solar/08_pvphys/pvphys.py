"""
Solar 08 — physical expected power from the register (MaStR) × spatial weather forecasts × a PV model (pvlib).

    P_phys(t) = Σ_cells Σ_archetypes  min( η_inv · L · p_dc(t; tilt, azimuth, cell) · DC_ca(D),  AC_ca(D) )

    A  capacity   DC_ca(D), AC_ca(D) = Σ kWp / kW of units in cell c, archetype a, that were *known* at the forecast:
                  commissioned ≤ D, registered ≤ D−2, not finally decommissioned before D (MaStR snapshot)
    B  geography  units → 1° × 1° cells (small cells merged into the nearest big one); one Open-Meteo day-ahead
                  forecast point per cell at its capacity-weighted centroid
    C  physics    GHI, DHI → DNI = (GHI − DHI)/cos z;  plane-of-array irradiance (Hay-Davies transposition, pvlib)
                  for each archetype (azimuth class × tilt class from MaStR);  cell temperature (Faiman, from T_air and
                  10 m wind);  p_dc = POA/1000 · (1 + γ (T_cell − 25 °C)),  γ = −0.37 %/K;  inverter clipping at AC.

The same leakage rules as all other solar methods: weather = day1/day2 blend of archived forecasts only.
Units are split into ground-mounted (F) and roof/other (R): reported 'actual' generation is grid feed-in, and
rooftop systems first cover their own household → different (seasonal) gains, learned by the layer on top.
Output (cached in 08_pvphys/cache/phys.pkl): day × 96 matrices on the solar F['days'] grid.
"""
from __future__ import annotations
import pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parents[1]))
import common as C                                                   # noqa: E402
from shared import mastr, weather_forecast as wf                     # noqa: E402

CACHE = HERE / "cache"
GRID_DEG = 1.0
MIN_SHARE = 0.004                     # cells with < 0.4 % of the capacity are merged into the nearest kept cell
VARS = ["shortwave_radiation", "diffuse_radiation", "temperature_2m", "wind_speed_10m"]
GAMMA, LOSS, ETA_INV = -0.0037, 0.90, 0.97
REGION_OF_STATE = {**{s: "S" for s in ["Bayern", "Baden-Württemberg"]},
                   **{s: "W" for s in ["Nordrhein-Westfalen", "Rheinland-Pfalz", "Hessen", "Saarland"]},
                   **{s: "N" for s in ["Niedersachsen", "Schleswig-Holstein", "Bremen", "Hamburg", "Mecklenburg-Vorpommern"]},
                   **{s: "E" for s in ["Brandenburg", "Berlin", "Sachsen", "Sachsen-Anhalt", "Thüringen"]}}
AZ = {"nord": 0, "nord-ost": 45, "ost": 90, "süd-ost": 135, "süd": 180, "süd-west": 225, "west": 270, "nord-west": 315}


# ── A + B: units → cells × archetypes → daily capacity tables ───────────────────────────────────────────
def _azimuth(s) -> str:
    s = str(s).strip().lower()
    if "nachgef" in s: return "trk"
    if "ost-west" in s or "ost/west" in s: return "EW"
    return str(AZ[s]) if s in AZ else "unk"


def _tilt(s) -> float:
    """MaStR tilt classes → representative angle (°)."""
    s = str(s).lower()
    for key, v in [("90 grad", 90.0), ("61 - 89", 70.0), ("41 - 60", 50.0), ("21 - 40", 30.0), ("5 - 20", 12.0),
                   ("unter 5", 3.0)]:
        if key in s: return v
    return np.nan                                                        # missing / tracked


def units() -> pd.DataFrame:
    U = mastr.parse()
    U = U[(U.country.fillna("Deutschland") == "Deutschland") & U.start.notna() & U.lat.notna() & (U.kw_ac > 0)].copy()
    U = U[~(U.status.fillna("").str.lower().str.contains("endgültig") & U.stop.isna())]   # decommissioned, no date
    dc = U.kw_dc.where(U.kw_dc > 0, U.kw_ac)                                       # Bruttoleistung = module kWp
    inv = U.kw_inv.where((U.kw_inv >= 0.3 * dc) & (U.kw_inv <= 1.5 * dc))          # inverter kW, if plausible
    U["kw_ac"] = np.minimum(inv.fillna(U.kw_ac), dc)                               # AC limit ≤ DC
    U["kw_dc"] = np.clip(dc, U.kw_ac, 2.0 * U.kw_ac)                               # obvious unit errors
    U["azc"] = U.az.map(_azimuth); U["tiltc"] = U.tilt.map(_tilt)
    free = U.siting.fillna("").str.contains("Frei")
    U.loc[U.azc.isin(["unk", "trk"]), "azc"] = "180"                               # unknown / tracking → south
    U["tiltc"] = U.tiltc.fillna(pd.Series(np.where(free, 25.0, 30.0), index=U.index))
    U["grp"] = np.where(free, "F", "R")                                            # F = ground-mounted, R = roof etc.
    U["arch"] = U.grp + ":" + U.azc + "/" + U.tiltc.astype(int).astype(str)
    U["region"] = U.state.map(REGION_OF_STATE).fillna("S")
    return U


def cells(U: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """1° cells; returns (cell table: lat, lon, GW, region) and the cell id of every unit."""
    key = (np.floor(U.lat / GRID_DEG).astype(int).astype(str) + "_" + np.floor(U.lon / GRID_DEG).astype(int).astype(str))
    w = U.kw_ac
    share = w.groupby(key).sum() / w.sum()
    kept = share[share >= MIN_SHARE].index
    cen = pd.DataFrame({"lat": (U.lat * w).groupby(key).sum() / w.groupby(key).sum(),
                        "lon": (U.lon * w).groupby(key).sum() / w.groupby(key).sum()})
    kc = cen.loc[kept]
    # merge small cells into the nearest kept centroid (distance in degrees, lon scaled by cos 51°)
    def nearest(k):
        if k in kept: return k
        d = (kc.lat - cen.lat[k]) ** 2 + ((kc.lon - cen.lon[k]) * 0.63) ** 2
        return d.idxmin()
    cell = key.map({k: nearest(k) for k in cen.index})
    w2 = w.groupby(cell).sum()
    tab = pd.DataFrame({"lat": ((U.lat * w).groupby(cell).sum() / w2).round(3),
                        "lon": ((U.lon * w).groupby(cell).sum() / w2).round(3), "GW": (w2 / 1e6).round(3),
                        "region": U.groupby(cell).apply(lambda g: g.groupby("region").kw_ac.sum().idxmax())})
    return tab.sort_values("GW", ascending=False), cell


def capacity_tables(U: pd.DataFrame, cell: pd.Series, days: pd.DatetimeIndex, known: bool = True) -> dict:
    """{'dc','ac'}: DataFrame day × (cell, arch) in kW. known=True: leakage-safe (registered ≤ D−2);
    known=False: hindsight (commissioning date only), for diagnostics."""
    on = U.start.dt.normalize()
    if known: on = pd.concat([on, U.reg.dt.normalize() + pd.Timedelta(days=2)], axis=1).max(axis=1)
    d0 = days[0]
    on, off = on.clip(lower=d0), U.stop.dt.normalize().clip(lower=d0)
    out = {}
    for k, col in [("dc", "kw_dc"), ("ac", "kw_ac")]:
        ev = pd.concat([pd.DataFrame({"day": on, "cell": cell, "arch": U.arch, "kw": U[col]}),
                        pd.DataFrame({"day": off, "cell": cell, "arch": U.arch, "kw": -U[col]}).dropna()])
        ev = ev[ev.day <= days[-1]]
        T = ev.pivot_table(index="day", columns=["cell", "arch"], values="kw", aggfunc="sum").fillna(0)
        out[k] = T.reindex(days, fill_value=0).cumsum()
    return out


# ── C: physics per cell ─────────────────────────────────────────────────────────────────────────────────
def _expand(daily: np.ndarray, qidx: pd.DatetimeIndex, days: pd.DatetimeIndex) -> np.ndarray:
    """Daily values → quarter-hours (local calendar day of each quarter)."""
    ld = pd.DatetimeIndex(qidx.tz_convert(C.TZ).date)
    pos = days.get_indexer(ld)
    out = np.full((len(qidx),) + daily.shape[1:], np.nan)
    ok = pos >= 0; out[ok] = daily[pos[ok]]
    return out


def p_dc_unit(poa, t_air, wind):
    import pvlib
    tc = pvlib.temperature.faiman(poa, t_air, wind)
    return np.clip(poa, 0, None) / 1000 * (1 + GAMMA * (tc - 25))


def build(refresh: bool = False) -> dict:
    p = CACHE / f"phys{wf.wx_suffix()}.pkl"
    if p.exists() and not refresh:
        return pickle.loads(p.read_bytes())
    import pvlib
    t0 = time.time(); F = C.build(); days = F["days"]
    U = units(); tab, cell = cells(U)
    print(f"{len(U):,} units, {U.kw_ac.sum() / 1e6:.1f} GW AC; {len(tab)} cells", flush=True)
    pts = {c: (r.lat, r.lon, r.GW, r.region) for c, r in tab.iterrows()}
    raw = wf.load_points_dayahead("solar_mastr_grid", pts, VARS, wf.SOLAR_START)
    B = wf.blend(raw, VARS, pts)
    cap = capacity_tables(U, cell, days, known=True)
    cap_hind = capacity_tables(U, cell, days, known=False)
    qidx = pd.date_range(B.index[0], B.index[-1], freq="15min"); mid = qidx + pd.Timedelta(minutes=7.5)
    acc = {k: np.zeros(len(qidx)) for k in ["P", "P_noclip", "P_F", "P_R", "poa", *[f"P_{r}" for r in C.REGIONS]]}
    per_cell = {k: [] for k in ["ghi", "dhi", "cs", "temp", "wind", "sin_el", "sin_az", "cos_az", "P", "P_noclip"]}
    for c, (lat, lon, gw, reg) in pts.items():
        sp = pvlib.solarposition.get_solarposition(mid, lat, lon, method="nrel_numpy")
        zen, saz = sp.apparent_zenith.values, sp.azimuth.values
        cs = C.clear_sky(90 - zen)[:, None]
        get = lambda v: B[[f"{v}|{c}"]]
        ghi = C._to_quarters(get("shortwave_radiation"), qidx, cs, "radiation")[:, 0]
        dhi = np.minimum(C._to_quarters(get("diffuse_radiation"), qidx, cs, "radiation")[:, 0], ghi)
        ta = C._to_quarters(get("temperature_2m"), qidx, cs, "instant")[:, 0]
        ws = C._to_quarters(get("wind_speed_10m"), qidx, cs, "instant")[:, 0]
        cz = np.cos(np.radians(zen))
        dni = np.where(zen < 88, np.clip((ghi - dhi) / np.maximum(cz, 0.035), 0, 1100), 0.0)
        dni_extra = pvlib.irradiance.get_extra_radiation(mid).values
        archs = cap["ac"][c].columns
        dc_c = _expand(cap["dc"][c][archs].values, qidx, days); ac_c = _expand(cap["ac"][c].values, qidx, days)
        pc_, pnc_ = np.zeros(len(qidx)), np.zeros(len(qidx))
        for j, a in enumerate(archs):
            grp, at = a.split(":"); az, tilt = at.split("/"); tilt = float(tilt)
            parts = [(90.0, .5), (270.0, .5)] if az == "EW" else [(float(az), 1.0)]
            pdc = 0
            for azd, f in parts:
                poa = pvlib.irradiance.get_total_irradiance(tilt, azd, zen, saz, dni, ghi, dhi, dni_extra=dni_extra,
                                                            model="haydavies", albedo=0.2)["poa_global"]
                poa = np.nan_to_num(np.asarray(poa, float), nan=0.0)
                pdc = pdc + f * p_dc_unit(poa, ta, ws)
                acc["poa"] += f * poa * ac_c[:, j]
            raw_ac = ETA_INV * LOSS * pdc * dc_c[:, j]
            pa = np.minimum(raw_ac, ac_c[:, j])
            acc["P"] += pa; acc["P_noclip"] += raw_ac; acc[f"P_{reg}"] += pa; acc[f"P_{grp}"] += pa
            pc_ += pa; pnc_ += raw_ac
        for k, v in [("ghi", ghi), ("dhi", dhi), ("cs", cs[:, 0]), ("temp", ta), ("wind", ws),
                     ("sin_el", np.cos(np.radians(zen))), ("sin_az", np.sin(np.radians(saz))),
                     ("cos_az", np.cos(np.radians(saz))), ("P", pc_ / 1000), ("P_noclip", pnc_ / 1000)]:
            per_cell[k].append(v.astype(np.float32))
        print(f"  cell {c} ({gw:.2f} GW, {len(archs)} archetypes) done ({time.time() - t0:.0f} s)", flush=True)
    tot_ac = _expand(cap["ac"].sum(1).values, qidx, days)
    M = {k: C._matrix(v / 1000, qidx).reindex(days) for k, v in acc.items() if k != "poa"}   # kW → MW
    M["poa"] = C._matrix(acc["poa"] / np.maximum(tot_ac, 1), qidx).reindex(days)              # capacity-weighted POA
    grp_of = cap["ac"].columns.get_level_values(1).str[0]
    out = {"M": M, "cap_ac": cap["ac"].sum(1) / 1000,
           "cap_ac_F": cap["ac"].loc[:, grp_of == "F"].sum(1) / 1000, "cap_ac_R": cap["ac"].loc[:, grp_of == "R"].sum(1) / 1000, "cap_dc": cap["dc"].sum(1) / 1000,
           "cap_ac_hindsight": cap_hind["ac"].sum(1) / 1000, "cells": tab,
           "arch_share": U.groupby("arch").kw_ac.sum().sort_values(ascending=False) / U.kw_ac.sum()}
    CACHE.mkdir(exist_ok=True); p.write_bytes(pickle.dumps(out))
    # per-cell inputs for the structured neural net (09_pvnet): day × 96 × cells
    names = list(pts)
    cube = {k: np.stack([C._matrix(v, qidx).reindex(days).values for v in per_cell[k]], -1).astype(np.float32)
            for k in per_cell}
    AC = cap["ac"]; cap_cell = AC.T.groupby(level=0).sum().T[names] / 1000                    # MW per cell
    top = U.groupby("arch").kw_ac.sum().sort_values(ascending=False).index[:15]
    mix = np.zeros((len(days), len(names), len(top) + 1), np.float32)
    for k, c in enumerate(names):
        sub = AC[c]; tot = sub.sum(1).replace(0, np.nan)
        for j, a in enumerate(top):
            if a in sub: mix[:, k, j] = (sub[a] / tot).fillna(0).values
        mix[:, k, -1] = 1 - mix[:, k, :-1].sum(1)                                              # "other"
    (CACHE / f"cells{wf.wx_suffix()}.pkl").write_bytes(pickle.dumps({"cube": cube, "cells": names, "cap_cell": cap_cell,
                                                    "mix": mix, "mix_names": list(top) + ["other"]}))
    print(f"physics built ({time.time() - t0:.0f} s)", flush=True)
    return out


if __name__ == "__main__":
    build(refresh="--refresh" in sys.argv)
