"""
Solar (challenge 4, DE_LU): shared features, protocol, evaluation and plots for all methods in solar/NN_*/.

Target   Y[D, k]  = ENTSO-E actual solar generation, MW, slot k = 0..95 of local day D (Arena ground truth)
Weather  ONLY archived day-ahead forecasts (Open-Meteo previous runs), never observations, for training AND
         forecasting. Per PV point: day1 (24 h lead) for local hours ≤ 14, day2 (48 h lead) after, so every
         value was really available at the D−1 18:00 deadline (see shared/weather_forecast.py).
         → data starts 2024-02-01 (radiation archive start).
History  target values up to D−2 only (same rule as load: shared/backtest.py).
Protocol same 4 validation blocks + test window as load (shared/protocol.py); hyper-parameters on val only.

Hourly → 15 min for radiation (values are means over the preceding hour) via the clear-sky index
    k_h = GHI_h / ⟨GHI_cs⟩_h ,   GHI_q = k(t_q) · GHI_cs(t_q)       (k linearly interpolated)
so sunrise/sunset have the right shape; GHI_cs = Haurwitz clear-sky model from the solar elevation.
Capacity proxy (causal): installed capacity declared at the start of year Y (ENTSO-E), linearly extrapolated
within the year with last year's growth:  cap(D) = c_Y + (c_Y − c_{Y−1}) · (doy − 1)/365.
"""
from __future__ import annotations
import json, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd

MODELS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODELS))
from shared import data, daylight, entsoe_data, protocol, weather_forecast as wf   # noqa: E402

SOLAR = Path(__file__).parent
CACHE = SOLAR / "cache"
TZ = data.TZ
SETS = {**protocol.BLOCKS, "test": None}
REGIONS = ["S", "W", "N", "E"]


# ── weather → day × 96 matrices ─────────────────────────────────────────────────────────────────────────
def clear_sky(elev_deg: np.ndarray) -> np.ndarray:
    """Haurwitz clear-sky GHI [W/m²]."""
    cz = np.sin(np.radians(elev_deg))
    return np.where(cz > 0, 1098 * cz * np.exp(-0.059 / np.maximum(cz, 1e-3)), 0.0)


def _to_quarters(h: pd.DataFrame, qidx: pd.DatetimeIndex, cs_q: np.ndarray, kind: str) -> np.ndarray:
    """Hourly (UTC stamp = end of hour for radiation, instant otherwise) → quarter-hour values at qidx (starts)."""
    mid = (qidx + pd.Timedelta(minutes=7.5)).asi8.astype(float)
    if kind == "radiation":
        # mean clear-sky over the hour ending at t: the 4 quarters starting at t−60, −45, −30, −15 min
        cs_s = pd.DataFrame(cs_q, index=qidx)
        cs_h = cs_s.rolling(4).mean().shift(-3)                 # value at quarter t−60 = mean of [t−60, t)
        cs_h = cs_h.reindex(h.index - pd.Timedelta(hours=1)).values
        k = np.clip(h.values / np.maximum(cs_h, 20.0), 0, 1.3)
        x = (h.index - pd.Timedelta(minutes=30)).asi8.astype(float)
    else:
        k, x = h.values, h.index.asi8.astype(float)
    out = np.empty((len(qidx), h.shape[1]))
    for j in range(h.shape[1]):
        ok = np.isfinite(k[:, j])
        out[:, j] = np.interp(mid, x[ok], k[ok, j], left=np.nan, right=np.nan)
    return out * cs_q if kind == "radiation" else out


def _matrix(values: np.ndarray, qidx: pd.DatetimeIndex) -> pd.DataFrame:
    M = data.to_daily_matrix(pd.Series(values, index=qidx))
    M.index = pd.DatetimeIndex(pd.to_datetime(M.index)); return M


def build(refresh: bool = False) -> dict:
    """Feature dict (cached in solar/cache/features.pkl). All matrices day × 96 on F['days']."""
    p = CACHE / f"features{wf.wx_suffix()}.pkl"
    if p.exists() and not refresh:
        return pickle.loads(p.read_bytes())
    t0 = time.time()
    raw = wf.load_solar_dayahead(); B = wf.solar_blend(raw)
    pts = wf.PV_POINTS; names = list(pts); w = np.array([pts[n][2] for n in names]); w = w / w.sum()
    qidx = pd.date_range(B.index[0], B.index[-1], freq="15min")
    mid = qidx + pd.Timedelta(minutes=7.5)
    cs_q = np.stack([clear_sky(daylight.solar_elevation_deg(mid, pts[n][0], pts[n][1])) for n in names], 1)
    get = lambda v: B[[f"{v}|{n}" for n in names]]
    ghi = _to_quarters(get("shortwave_radiation"), qidx, cs_q, "radiation")
    dhi = _to_quarters(get("diffuse_radiation"), qidx, cs_q, "radiation")
    cloud = _to_quarters(get("cloud_cover"), qidx, cs_q, "instant")
    temp = _to_quarters(get("temperature_2m"), qidx, cs_q, "instant")
    W = {"ghi": ghi @ w, "dhi": np.minimum(dhi, ghi) @ w, "cloud": cloud @ w, "temp": temp @ w, "cs": cs_q @ w}
    for r in REGIONS:
        m = np.array([pts[n][3] == r for n in names]); W[f"ghi_{r}"] = ghi[:, m] @ (w[m] / w[m].sum())
    M = {k: _matrix(v, qidx) for k, v in W.items()}
    days = M["ghi"].index
    snow_h = get("snowfall") @ w                                            # cm per hour, weighted
    snow_d = snow_h.groupby(snow_h.index.tz_convert(TZ).date).sum(); snow_d.index = pd.DatetimeIndex(snow_d.index)
    snow_d = snow_d.reindex(days).fillna(0)
    snow3 = snow_d.rolling(3, min_periods=1).sum()                          # forecast snowfall D−2 … D

    Y = data.to_daily_matrix(entsoe_data.solar_entsoe(refresh=False)); Y.index = pd.DatetimeIndex(pd.to_datetime(Y.index))
    T = data.to_daily_matrix(entsoe_data.solar_forecast_entsoe(refresh=False)); T.index = pd.DatetimeIndex(pd.to_datetime(T.index))
    capy = entsoe_data.solar_capacity()
    yr = days.year.values
    c0, cm1 = capy.reindex(yr).values, capy.reindex(yr - 1).values
    cap = c0 + (c0 - cm1) * (days.dayofyear.values - 1) / 365

    elev = _matrix(daylight.solar_elevation_deg(mid), qidx)
    from shared import features as lf                                          # holiday share (population-weighted)
    cal = pd.DataFrame({"sat": (days.dayofweek == 5).astype(float), "sun": (days.dayofweek == 6).astype(float),
                        "pub": lf._public_share(days).reindex(days).fillna(0).values}, index=days)
    F = {"days": days, "Y": Y.reindex(days), "TSO": T.reindex(days), "cap": pd.Series(cap, index=days),
         "snow3": snow3, "elev": elev.reindex(days), "cal": cal, **{k: v.reindex(days) for k, v in M.items()}}
    CACHE.mkdir(exist_ok=True); p.write_bytes(pickle.dumps(F))
    print(f"features built: {len(days)} days {days[0].date()} → {days[-1].date()} ({time.time() - t0:.0f} s)")
    return F


def weather_ok(F) -> np.ndarray:
    """Days with complete weather features."""
    return np.isfinite(np.hstack([F[k].values for k in ["ghi", "dhi", "cloud", "temp", "cs"]])).all(1)


def train_mask(F, D: pd.Timestamp, extra_ok=None) -> np.ndarray:
    """Days usable for training at forecast day D: ≤ D−2, target and weather complete."""
    m = (F["days"] <= D - pd.Timedelta(days=2)) & np.isfinite(F["Y"].values).all(1) & weather_ok(F)
    return m if extra_ok is None else m & extra_ok


# ── common design matrices ───────────────────────────────────────────────────────────────────────────────
def slot_features(F) -> tuple[np.ndarray, list[str]]:
    """Pointwise rows (day, slot) → (n_days, 96, m) array of per-slot features (for ridge / GBDT)."""
    n = len(F["days"]); slot = np.broadcast_to(np.arange(96), (n, 96))
    doy = np.broadcast_to((F["days"].dayofyear.values / 365.25 * 2 * np.pi)[:, None], (n, 96))
    ghi, cs = F["ghi"].values, F["cs"].values
    cols = {"ghi": ghi, "dhi": F["dhi"].values, "beam": ghi - F["dhi"].values, "cs": cs,
            "csi": np.where(cs > 20, ghi / np.maximum(cs, 20), 0), "cloud": F["cloud"].values, "temp": F["temp"].values,
            **{f"ghi_{r}": F[f"ghi_{r}"].values for r in REGIONS}, "elev": F["elev"].values,
            "sin_h": np.sin(2 * np.pi * slot / 96), "cos_h": np.cos(2 * np.pi * slot / 96),
            "sin_doy": np.sin(doy), "cos_doy": np.cos(doy),
            "snow3": np.broadcast_to(F["snow3"].values[:, None], (n, 96)),
            **{c: np.broadcast_to(F["cal"][c].values[:, None], (n, 96)) for c in ["sat", "sun", "pub"]}}
    return np.stack(list(cols.values()), -1), list(cols)


def hourly(M: np.ndarray) -> np.ndarray:
    return M.reshape(len(M), 24, 4).mean(-1)


def upsample(v48: np.ndarray) -> np.ndarray:
    """(n, 48) hourly means for D−1, D → (n, 96) quarter-hours of D; mean-preserving cubic spline through the
    cumulative sum (as load model 16)."""
    from scipy.interpolate import CubicSpline
    X = np.arange(0, 193, 4); C = np.concatenate([np.zeros((len(v48), 1)), np.cumsum(v48 * 4, 1)], 1)
    return np.diff(CubicSpline(X, C, axis=1, bc_type="not-a-knot")(np.arange(193)), axis=1)[:, 96:]


def night(F) -> np.ndarray:
    """True where the clear-sky GHI is ~0 at all PV points (sun below horizon) → generation forced to 0."""
    return F["cs"].values < 1.0


def day_features(F) -> np.ndarray:
    """Daily vector (for MLPs): hourly ghi, dhi, cloud, cs (4×24) + regional daily ghi (4) + temp mean, snow3, season,
    calendar (Sat, Sun, public-holiday share: low demand → negative prices → curtailment)."""
    doy = F["days"].dayofyear.values / 365.25 * 2 * np.pi
    return np.hstack([hourly(F[k].values) for k in ["ghi", "dhi", "cloud", "cs"]]
                     + [np.stack([F[f"ghi_{r}"].values.mean(1) for r in REGIONS], 1),
                        F["temp"].values.mean(1, keepdims=True), F["snow3"].values[:, None],
                        np.sin(doy)[:, None], np.cos(doy)[:, None], F["cal"].values])


def mlp_fit(X: np.ndarray, Y: np.ndarray, alpha: float, seeds: int = 3, hidden=(128,)):
    """Standardise X and Y, fit `seeds` MLPs (sklearn, CPU), return predict(x) = mean over seeds (original units)."""
    from sklearn.neural_network import MLPRegressor
    mu, sd = X.mean(0), X.std(0) + 1e-6; tm, ts = Y.mean(0), Y.std(0) + 1e-6
    nets = [MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha, max_iter=400, random_state=s,
                         learning_rate_init=1e-3).fit((X - mu) / sd, (Y - tm) / ts) for s in range(seeds)]
    return lambda x: np.mean([n.predict(((x - mu) / sd)[None])[0] for n in nets], 0) * ts + tm


class Refit:
    """Refit a model every `every` days on data ≤ D−2 (walk-forward), cache the latest fit."""
    def __init__(self, fit, every: int = 7):
        self.fit, self.every, self.D, self.m = fit, every, None, None

    def __call__(self, D: pd.Timestamp):
        if self.D is None or (D - self.D).days >= self.every:
            self.m, self.D = self.fit(D), D
        return self.m


# ── evaluation ───────────────────────────────────────────────────────────────────────────────────────────
def set_days(name: str) -> list[pd.Timestamp]:
    ds = protocol.TEST if name == "test" else protocol.block_days(protocol.BLOCKS[name])
    return [pd.Timestamp(d) for d in ds]


def _rmse(e) -> float:
    return float(np.sqrt(np.mean(np.square(e))))


def _run_set(make, F, name: str) -> tuple[str, pd.DataFrame, float]:
    t0 = time.time(); f = make(); rows = []; Y = F["Y"]
    for D in set_days(name):
        y = Y.loc[D].values
        if not np.isfinite(y).all(): continue
        yh = np.clip(np.asarray(f(D), dtype=float), 0, None)
        assert yh.shape == (96,) and np.isfinite(yh).all(), f"{name} {D}: bad forecast"
        rows.append(pd.DataFrame({"set": name, "day": D.date(), "slot": np.arange(96), "actual": y, "forecast": yh}))
    return name, pd.concat(rows), time.time() - t0


def run_sets(make, F, sets, n_jobs: int = 5):
    """Walk-forward over the given sets (in parallel processes); returns ({set: frame}, {set: seconds})."""
    if n_jobs == 1:
        out = [_run_set(make, F, s) for s in sets]
    else:
        from joblib import Parallel, delayed, parallel_config
        n = min(n_jobs, len(sets))
        with parallel_config(backend="loky", inner_max_num_threads=max(1, 10 // n)):   # 11 cores: no oversubscription
            out = Parallel(n_jobs=n)(delayed(_run_set)(make, F, s) for s in sets)
    return {s: r for s, r, _ in out}, {s: t for s, _, t in out}


def scores(res: dict) -> dict:
    out = {s: _rmse(r.forecast - r.actual) for s, r in res.items()}
    val = [s for s in res if s != "test"]
    if len(val) == 4:
        out["val_long"] = float(np.sqrt(np.mean([out[s] ** 2 for s in val])))
    return out


def val_score(make, F, n_jobs: int = 4) -> dict:
    res, _ = run_sets(make, F, list(protocol.BLOCKS), n_jobs); return scores(res)


def final(name: str, make, F, out: Path, n_jobs: int = 5, extra: dict | None = None) -> dict:
    """Run val + test, save forecasts / summary / plots into `out`."""
    t0 = time.time()
    res, secs = run_sets(make, F, list(SETS), n_jobs)
    wall = time.time() - t0
    R = pd.concat(res.values(), ignore_index=True); R["error"] = R.forecast - R.actual
    sc = scores(res); te = res["test"]
    ss = ((te.actual - te.actual.mean()) ** 2).sum()
    n_days = R.groupby("set").day.nunique().sum()
    summ = {"method": name, **{k: round(v, 1) for k, v in sc.items()},
            "test_mae": round(float(te.eval("forecast - actual").abs().mean()), 1),
            "test_bias": round(float(te.eval("forecast - actual").mean()), 1),
            "test_r2": round(float(1 - ((te.forecast - te.actual) ** 2).sum() / ss), 4),
            "eval_wall_s": round(wall, 1), "eval_cpu_s": round(sum(secs.values()), 1),
            "ms_per_day": round(1000 * sum(secs.values()) / n_days, 1), **(extra or {})}
    out.mkdir(parents=True, exist_ok=True)
    R.to_csv(out / "forecasts.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
    plot_method(R, summ, out)
    print(json.dumps(summ, default=str), flush=True)
    return summ


# ── plots ────────────────────────────────────────────────────────────────────────────────────────────────
BLUE, ORANGE, GREY, GRID = "#257de0", "#f47230", "#666666", "#e6e6e6"


def _style(ax):
    ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
    ax.tick_params(colors=GREY, labelsize=8); ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k")


def _ts(df):
    return pd.to_datetime(df.day) + pd.to_timedelta(df.slot * 15, unit="min")


def plot_method(R: pd.DataFrame, summ: dict, out: Path) -> None:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sets = list(SETS)
    # 1) all five windows, 28 days each: actual vs forecast
    fig, axes = plt.subplots(5, 1, figsize=(14, 15))
    for ax, s in zip(axes, sets):
        d = R[R.set == s]; t = _ts(d)
        ax.plot(t, d.actual, color=BLUE, lw=1.1, label="actual (ENTSO-E)")
        ax.plot(t, d.forecast, color=ORANGE, lw=1.1, label="forecast")
        ax.set_title(f"{s}  ·  RMSE {summ.get(s, np.nan):,.0f} MW", loc="left", fontsize=10.5); _style(ax)
    axes[0].legend(frameon=False, fontsize=9, ncol=2, loc="upper right")
    fig.suptitle(f"{summ['method']}  ·  val_long {summ.get('val_long', np.nan):,.0f} MW · test {summ['test']:,.0f} MW · "
                 f"R² test {summ['test_r2']:.3f}", x=.01, ha="left", fontsize=12)
    fig.tight_layout(); fig.savefig(out / "curves_all_windows.png", dpi=110); plt.close(fig)
    # 2) example days: best / median / worst day (by RMSE) of summer, spring and test
    fig, axes = plt.subplots(3, 3, figsize=(14, 9), sharey="row")
    for r, s in enumerate(["summer", "spring", "test"]):
        d = R[R.set == s]; e = d.groupby("day").apply(lambda g: _rmse(g.forecast - g.actual), include_groups=False).sort_values()
        for c, (lab, day) in enumerate([("best", e.index[0]), ("median", e.index[len(e) // 2]), ("worst", e.index[-1])]):
            g = d[d.day == day]; ax = axes[r, c]; h = g.slot / 4
            ax.fill_between(h, g.actual, color=BLUE, alpha=.15, lw=0); ax.plot(h, g.actual, color=BLUE, lw=1.4)
            ax.plot(h, g.forecast, color=ORANGE, lw=1.4)
            ax.set_title(f"{s} {lab}: {pd.Timestamp(day):%a %d %b %Y} · RMSE {e[day]:,.0f}", fontsize=9.5, loc="left")
            ax.set_xlim(3, 22); _style(ax)
    fig.suptitle(f"{summ['method']}: example days (blue = actual, orange = forecast; x = hour)", x=.01, ha="left")
    fig.tight_layout(); fig.savefig(out / "example_days.png", dpi=110); plt.close(fig)
    # 3) daily RMSE per window
    fig, ax = plt.subplots(figsize=(14, 3.5))
    dd = R.groupby(["set", "day"], sort=False).apply(lambda g: _rmse(g.forecast - g.actual), include_groups=False)
    cols = ["#257de0", "#2ca58d", "#f2b134", "#d1495b", "#555555"]
    x0 = 0
    for s, col in zip(sets, cols):
        v = dd[s].values; ax.bar(np.arange(x0, x0 + len(v)), v, color=col, width=.8, label=s); x0 += len(v) + 3
    ax.legend(frameon=False, fontsize=8, ncol=5); ax.set_title("RMSE per forecast day (MW)", loc="left", fontsize=10.5)
    ax.set_xticks([]); _style(ax); fig.tight_layout(); fig.savefig(out / "daily_rmse.png", dpi=110); plt.close(fig)
