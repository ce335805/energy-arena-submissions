"""
Weather points ("cells") for wind. Two grids, switched by the environment variable WIND_GRID:

    hand   (default)  shared/weather_forecast.WIND_POINTS: 23 onshore / 7 offshore points placed by hand,
                      fixed GW weights per point (≈ 2025 federal-state totals)
    dense  (onshore)  K = 70 cells from k-means on the coordinates of all MaStR onshore turbines, weighted by kW;
                      each cell's weather point = its capacity centroid. Weights are the MaStR capacity known at D
                      (time-varying), so new parks enter where they are built.

Why: the median turbine is 38 km from its hand point (p90 75 km); a front moving at ~50 km/h makes that ~1 h of
timing offset, and one grid-point sample cannot represent a 50 km cluster (E[f(v)] ≠ f(E[v]) for the v³ curve).
Run: python cells.py   (from research/wind) → onshore/cache/dense_cells.json + download of their forecasts.
"""
import json, os, sys
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import numpy as np
from shared import weather_forecast as wf

K_DENSE = 70
GRID = os.environ.get("WIND_GRID", "hand")
FILE = HERE / "onshore" / "cache" / "dense_cells.json"


def dense(kind: str) -> bool:
    return GRID == "dense" and kind == "onshore"


def suffix(kind: str) -> str:
    return "_dense" if dense(kind) else ""


def make_dense(K: int = K_DENSE) -> dict:
    from sklearn.cluster import KMeans
    from shared import mastr
    U = mastr.parse_wind()
    U = U[(U.site == "Windenergie an Land") & U.lat.notna() & (U.kw > 0) & (U.status != "In Planung")]
    c = np.cos(np.radians(51)); Z = np.c_[U.lat.values, U.lon.values * c]
    km = KMeans(K, n_init=10, random_state=0).fit(Z, sample_weight=U.kw.values)
    hand = wf.WIND_POINTS["onshore"]; H = np.array([(v[0], v[1] * c) for v in hand.values()]); reg = [v[3] for v in hand.values()]
    pts = {}
    for k in range(K):
        g = U[km.labels_ == k]; w = g.kw.values
        lat, lon = np.average(g.lat, weights=w), np.average(g.lon, weights=w)
        r = reg[((H - [lat, lon * c]) ** 2).sum(1).argmin()]                     # region N/E/W/S of the nearest hand point
        pts[f"c{k:02d}"] = (round(float(lat), 3), round(float(lon), 3), round(float(w.sum() / 1e6), 3), r)
    FILE.parent.mkdir(parents=True, exist_ok=True); FILE.write_text(json.dumps(pts, indent=0))
    return pts


def points(kind: str) -> dict:
    if not dense(kind):
        return wf.WIND_POINTS[kind]
    return {k: tuple(v) for k, v in json.loads(FILE.read_text()).items()} if FILE.exists() else make_dense()


def weather(kind: str):
    """Raw hourly archive for the grid's points."""
    if not dense(kind):
        return wf.load_wind_dayahead(kind)
    return wf.load_points_dayahead("wind_onshore_dense", points(kind), wf.WIND_VARS, wf.WIND_START)


if __name__ == "__main__":
    os.environ["WIND_GRID"] = GRID = "dense"
    P = make_dense(); g = np.array([v[2] for v in P.values()])
    print(f"{len(P)} cells, GW per cell: min {g.min():.2f} median {np.median(g):.2f} max {g.max():.2f}")
    from collections import Counter; print("regions:", Counter(v[3] for v in P.values()))
    weather("onshore")
    print("download done")
