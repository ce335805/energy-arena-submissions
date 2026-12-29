"""
Wind (DE_LU onshore = challenge 6, offshore = challenge 64): features, protocol, evaluation and plots.
Same set-up as solar (research/solar/common.py); everything is parameterised by kind = 'onshore' | 'offshore'.

Target   Y[D, k]  = SMARD actual wind generation, MW, slot k = 0..95 of local day D (the Arena's public truth)
Weather  ONLY archived day-ahead forecasts (Open-Meteo previous runs), never observations, for training AND
         forecasting: day1 (24 h lead) for local hours ≤ 14, day2 (48 h lead) after → known at D−1 18:00.
         wind_speed_100m is archived from ~2024-02-20 → data start 2024-03-01.
History  target values up to D−2 only.  Protocol: 4 validation blocks + test window (shared/protocol.py).

Physics: a turbine converts wind to power along a power curve  P(v) ∝ v³  between cut-in (≈3 m/s) and rated speed,
flat at rated power up to cut-out (≈25 m/s), 0 above (storm shutdown). The fleet curve is smoother (different
turbines, sites, hub heights, forecast-grid smoothing), so we give the models a FAMILY of normalised curves

    pc_r(v) = clip((v³ − 3³)/(r³ − 3³), 0, 1) · [v < 25],     r ∈ {8, 10, 12, 14} m/s

aggregated capacity-weighted over the points; linear combinations of them approximate any monotone fleet curve.
Capacity proxy (causal): cap(D) = c_Y + (c_Y − c_{Y−1})·(doy−1)/365 from the ENTSO-E capacity declared per year.
"""
from __future__ import annotations
import json, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd

MODELS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODELS))
from shared import data, entsoe_data, protocol, smard_gen, weather_forecast as wf   # noqa: E402

WIND = Path(__file__).parent
TZ = data.TZ
SETS = {**protocol.BLOCKS, "test": None}
RATED = [8, 10, 12, 14]
KINDS = {"onshore": {"regions": ["N", "E", "W", "S"], "label": "Wind onshore", "challenge": 6},
         "offshore": {"regions": ["NS", "BS"], "label": "Wind offshore", "challenge": 64}}


def out_dir(kind: str, method: str) -> Path:
    import cells
    return WIND / kind / (method + cells.suffix(kind))


# ── weather → day × 96 matrices ─────────────────────────────────────────────────────────────────────────
def pc(v: np.ndarray, rated: float, cut_in: float = 3.0, cut_out: float = 25.0) -> np.ndarray:
    x = np.clip((v ** 3 - cut_in ** 3) / (rated ** 3 - cut_in ** 3), 0, 1)
    return np.where(v < cut_out, x, 0.0)


def _quarters(h: pd.DataFrame, qidx: pd.DatetimeIndex) -> np.ndarray:
    """Hourly instantaneous values (UTC) → linear interpolation at quarter-hour mid-points."""
    mid = (qidx + pd.Timedelta(minutes=7.5)).asi8.astype(float); x = h.index.asi8.astype(float)
    out = np.empty((len(qidx), h.shape[1]))
    for j in range(h.shape[1]):
        ok = np.isfinite(h.values[:, j]); out[:, j] = np.interp(mid, x[ok], h.values[ok, j], left=np.nan, right=np.nan)
    return out


def _matrix(values: np.ndarray, qidx: pd.DatetimeIndex) -> pd.DataFrame:
    M = data.to_daily_matrix(pd.Series(values, index=qidx))
    M.index = pd.DatetimeIndex(pd.to_datetime(M.index)); return M


def _daily(s: pd.Series) -> pd.DataFrame:
    M = data.to_daily_matrix(s); M.index = pd.DatetimeIndex(pd.to_datetime(M.index)); return M


def build(kind: str, refresh: bool = False) -> dict:
    """Feature dict (cached in wind/<kind>/cache/features.pkl). All matrices day × 96 on F['days']."""
    import cells
    cache = WIND / kind / "cache"; p = cache / f"features{cells.suffix(kind)}{wf.wx_suffix()}.pkl"
    if p.exists() and not refresh:
        return pickle.loads(p.read_bytes())
    t0 = time.time(); K = KINDS[kind]
    pts = cells.points(kind); names = list(pts)
    w = np.array([pts[n][2] for n in names]); w = w / w.sum()
    B = wf.blend(cells.weather(kind), wf.WIND_VARS, names)
    B = B[B.index >= pd.Timestamp(wf.WIND_START, tz="UTC")]
    qidx = pd.date_range(B.index[0], B.index[-1], freq="15min")
    get = lambda v: B[[f"{v}|{n}" for n in names]]
    if cells.dense(kind):        # time-varying weights: MaStR capacity per cell known at the (local) day
        import windphys
        dd = pd.DatetimeIndex(qidx.tz_convert(TZ).date)
        cap_d = windphys.capacity(windphys.turbines(kind), pd.date_range(dd[0], dd[-1]), ["cell"], len(names))
        Wq = pd.DataFrame(cap_d, index=pd.date_range(dd[0], dd[-1])).reindex(dd).values
        Wq = Wq / Wq.sum(1, keepdims=True)
    else:
        Wq = np.broadcast_to(w, (len(qidx), len(names)))
    agg = lambda x, m=slice(None): (x[:, m] * Wq[:, m]).sum(1) / Wq[:, m].sum(1)
    ws = _quarters(get("wind_speed_100m"), qidx)
    ws10 = _quarters(get("wind_speed_10m"), qidx)
    gust = _quarters(get("wind_gusts_10m"), qidx)
    temp = _quarters(get("temperature_2m"), qidx)
    d = np.radians(get("wind_direction_100m").values); sp = get("wind_speed_100m").values   # wind FROM direction
    u = _quarters(pd.DataFrame(-sp * np.sin(d), index=B.index), qidx)                      # interpolate vectors,
    vv = _quarters(pd.DataFrame(-sp * np.cos(d), index=B.index), qidx)                     # not angles
    W = {"ws": agg(ws), "ws10": agg(ws10), "gust": agg(gust), "temp": agg(temp), "u": agg(u), "v": agg(vv),
         "storm": agg((ws > 22).astype(float)),                            # share of capacity near cut-out
         **{f"pc{r}": agg(pc(ws, r)) for r in RATED}}
    W["shear"] = np.log(np.maximum(W["ws"], .5) / np.maximum(W["ws10"], .5))   # stable night air → high shear
    for r in K["regions"]:
        m = np.array([pts[n][3] == r for n in names]); W[f"pc12_{r}"] = agg(pc(ws, 12), m)
    M = {k: _matrix(v, qidx) for k, v in W.items()}
    days = M["ws"].index

    Y = _daily(smard_gen.series(f"wind_{kind}", refresh=False))
    T = _daily(entsoe_data.wind_forecast_entsoe(kind, refresh=False))
    capy = entsoe_data.wind_capacity(kind); yr = days.year.values
    c0, cm1 = capy.reindex(yr).values, capy.reindex(yr - 1).values
    cap = c0 + (c0 - cm1) * (days.dayofyear.values - 1) / 365
    from shared import features as lf
    cal = pd.DataFrame({"sat": (days.dayofweek == 5).astype(float), "sun": (days.dayofweek == 6).astype(float),
                        "pub": lf._public_share(days).reindex(days).fillna(0).values}, index=days)
    # forecast PV-weighted radiation (from the solar features): sunny low-demand hours → negative prices → curtailment
    sp_ = MODELS / "solar" / "cache" / f"features{wf.wx_suffix()}.pkl"
    ghi = pickle.loads(sp_.read_bytes())["ghi"].reindex(days) if sp_.exists() else pd.DataFrame(0.0, index=days, columns=range(96))
    F = {"kind": kind, "label": K["label"], "regions": K["regions"], "days": days, "Y": Y.reindex(days),
         "TSO": T.reindex(days), "cap": pd.Series(cap, index=days), "cal": cal, "ghi": ghi.fillna(0.0),
         **{k: v.reindex(days) for k, v in M.items()}}
    cache.mkdir(parents=True, exist_ok=True); p.write_bytes(pickle.dumps(F))
    print(f"{kind} features built: {len(days)} days {days[0].date()} → {days[-1].date()} ({time.time() - t0:.0f} s)")
    return F


WX = ["ws", "ws10", "gust", "temp", "u", "v"]


def weather_ok(F) -> np.ndarray:
    return np.isfinite(np.hstack([F[k].values for k in WX])).all(1)


def train_mask(F, D: pd.Timestamp, extra_ok=None) -> np.ndarray:
    """Days usable for training at forecast day D: ≤ D−2, target and weather complete."""
    m = (F["days"] <= D - pd.Timedelta(days=2)) & np.isfinite(F["Y"].values).all(1) & weather_ok(F)
    return m if extra_ok is None else m & extra_ok


# ── common design matrices ───────────────────────────────────────────────────────────────────────────────
def slot_features(F) -> tuple[np.ndarray, list[str]]:
    """Pointwise rows (day, slot) → (n_days, 96, m) per-slot features (ridge / GBDT)."""
    n = len(F["days"]); slot = np.broadcast_to(np.arange(96), (n, 96))
    doy = np.broadcast_to((F["days"].dayofyear.values / 365.25 * 2 * np.pi)[:, None], (n, 96))
    cols = {**{f"pc{r}": F[f"pc{r}"].values for r in RATED},
            **{f"pc12_{r}": F[f"pc12_{r}"].values for r in F["regions"]},
            **{k: F[k].values for k in ["ws", "ws10", "gust", "shear", "storm", "u", "v", "temp"]},
            "ghi": F["ghi"].values, "sin_h": np.sin(2 * np.pi * slot / 96), "cos_h": np.cos(2 * np.pi * slot / 96),
            "sin_doy": np.sin(doy), "cos_doy": np.cos(doy),
            **{c: np.broadcast_to(F["cal"][c].values[:, None], (n, 96)) for c in ["sat", "sun", "pub"]}}
    return np.stack(list(cols.values()), -1), list(cols)


def hourly(M: np.ndarray) -> np.ndarray:
    return M.reshape(len(M), 24, 4).mean(-1)


def upsample(v48: np.ndarray) -> np.ndarray:
    """(n, 48) hourly means for D−1, D → (n, 96) quarter-hours of D (mean-preserving cubic spline, as load/16)."""
    from scipy.interpolate import CubicSpline
    X = np.arange(0, 193, 4); C = np.concatenate([np.zeros((len(v48), 1)), np.cumsum(v48 * 4, 1)], 1)
    return np.diff(CubicSpline(X, C, axis=1, bc_type="not-a-knot")(np.arange(193)), axis=1)[:, 96:]


def day_features(F) -> np.ndarray:
    """Daily vector (MLPs): hourly pc12, wind speed, storm share, shear, regional pc12 (24 each), daily mean
    u, v, temp, daily ghi, season, calendar."""
    doy = F["days"].dayofyear.values / 365.25 * 2 * np.pi
    return np.hstack([hourly(F[k].values) for k in ["pc12", "ws", "storm", "shear"] + [f"pc12_{r}" for r in F["regions"]]]
                     + [np.stack([F[k].values.mean(1) for k in ["u", "v", "temp"]], 1), F["ghi"].values.mean(1, keepdims=True),
                        np.sin(doy)[:, None], np.cos(doy)[:, None], F["cal"].values])


def mlp_fit(X: np.ndarray, Y: np.ndarray, alpha: float, seeds: int = 3, hidden=(128,)):
    """Standardise X and Y, fit `seeds` MLPs (sklearn, CPU), return predict(x) = mean over seeds."""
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


def _run_set(make, F, name: str):
    t0 = time.time(); f = make(); rows = []; Y = F["Y"]
    for D in set_days(name):
        y = Y.loc[D].values
        if not np.isfinite(y).all(): continue
        yh = np.clip(np.asarray(f(D), dtype=float), 0, None)
        assert yh.shape == (96,) and np.isfinite(yh).all(), f"{name} {D}: bad forecast"
        rows.append(pd.DataFrame({"set": name, "day": D.date(), "slot": np.arange(96), "actual": y, "forecast": yh}))
    return name, pd.concat(rows), time.time() - t0


def run_sets(make, F, sets, n_jobs: int = 5, threads: int = 10):
    """Walk-forward over the sets in parallel processes; `threads` = total BLAS threads to share."""
    if n_jobs == 1:
        out = [_run_set(make, F, s) for s in sets]
    else:
        from joblib import Parallel, delayed, parallel_config
        n = min(n_jobs, len(sets))
        with parallel_config(backend="loky", inner_max_num_threads=max(1, threads // n)):
            out = Parallel(n_jobs=n)(delayed(_run_set)(make, F, s) for s in sets)
    return {s: r for s, r, _ in out}, {s: t for s, _, t in out}


def scores(res: dict) -> dict:
    out = {s: _rmse(r.forecast - r.actual) for s, r in res.items()}
    val = [s for s in res if s != "test"]
    if len(val) == 4:
        out["val_long"] = float(np.sqrt(np.mean([out[s] ** 2 for s in val])))
    return out


def val_score(make, F, n_jobs: int = 4, threads: int = 10) -> dict:
    res, _ = run_sets(make, F, list(protocol.BLOCKS), n_jobs, threads); return scores(res)


def final(name: str, make, F, out: Path, n_jobs: int = 5, threads: int = 10, extra: dict | None = None) -> dict:
    """Run val + test, save forecasts / summary / plots into `out`."""
    t0 = time.time()
    res, secs = run_sets(make, F, list(SETS), n_jobs, threads)
    wall = time.time() - t0
    R = pd.concat(res.values(), ignore_index=True); R["error"] = R.forecast - R.actual
    sc = scores(res); te = res["test"]
    ss = ((te.actual - te.actual.mean()) ** 2).sum(); n_days = R.groupby("set").day.nunique().sum()
    va = R[R.set != "test"]; ssv = ((va.actual - va.actual.mean()) ** 2).sum()
    summ = {"method": name, "kind": F["kind"], **{k: round(v, 1) for k, v in sc.items()},
            "val_r2": round(float(1 - (va.error ** 2).sum() / ssv), 4),
            "test_mae": round(float(te.eval("forecast - actual").abs().mean()), 1),
            "test_bias": round(float(te.eval("forecast - actual").mean()), 1),
            "test_r2": round(float(1 - ((te.forecast - te.actual) ** 2).sum() / ss), 4),
            "mean_actual_val": round(float(va.actual.mean()), 1),
            "eval_wall_s": round(wall, 1), "eval_cpu_s": round(sum(secs.values()), 1),
            "ms_per_day": round(1000 * sum(secs.values()) / n_days, 1), **(extra or {})}
    out.mkdir(parents=True, exist_ok=True)
    R.to_csv(out / "forecasts.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
    plot_method(R, summ, out, F["label"])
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


def plot_method(R: pd.DataFrame, summ: dict, out: Path, label: str) -> None:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sets = list(SETS)
    fig, axes = plt.subplots(5, 1, figsize=(14, 15))
    for ax, s in zip(axes, sets):
        d = R[R.set == s]; t = _ts(d)
        ax.plot(t, d.actual, color=BLUE, lw=1.1, label="actual (SMARD)")
        ax.plot(t, d.forecast, color=ORANGE, lw=1.1, label="forecast")
        ax.set_title(f"{s}  ·  RMSE {summ.get(s, np.nan):,.0f} MW", loc="left", fontsize=10.5); _style(ax)
    axes[0].legend(frameon=False, fontsize=9, ncol=2, loc="upper right")
    fig.suptitle(f"{label}: {summ['method']}  ·  val_long {summ.get('val_long', np.nan):,.0f} MW · test {summ['test']:,.0f} MW · "
                 f"R² test {summ['test_r2']:.3f}", x=.01, ha="left", fontsize=12)
    fig.tight_layout(); fig.savefig(out / "curves_all_windows.png", dpi=110); plt.close(fig)
    fig, axes = plt.subplots(3, 3, figsize=(14, 9), sharey="row")
    for r, s in enumerate(["Xmas/NY", "summer", "test"]):
        d = R[R.set == s]; e = d.groupby("day").apply(lambda g: _rmse(g.forecast - g.actual), include_groups=False).sort_values()
        for c, (lab, day) in enumerate([("best", e.index[0]), ("median", e.index[len(e) // 2]), ("worst", e.index[-1])]):
            g = d[d.day == day]; ax = axes[r, c]; h = g.slot / 4
            ax.fill_between(h, g.actual, color=BLUE, alpha=.15, lw=0); ax.plot(h, g.actual, color=BLUE, lw=1.4)
            ax.plot(h, g.forecast, color=ORANGE, lw=1.4)
            ax.set_title(f"{s} {lab}: {pd.Timestamp(day):%a %d %b %Y} · RMSE {e[day]:,.0f}", fontsize=9.5, loc="left")
            ax.set_xlim(0, 24); _style(ax)
    fig.suptitle(f"{label}: {summ['method']} — example days (blue = actual, orange = forecast; x = hour)", x=.01, ha="left")
    fig.tight_layout(); fig.savefig(out / "example_days.png", dpi=110); plt.close(fig)
    fig, ax = plt.subplots(figsize=(14, 3.5))
    dd = R.groupby(["set", "day"], sort=False).apply(lambda g: _rmse(g.forecast - g.actual), include_groups=False)
    x0 = 0
    for s, col in zip(sets, ["#257de0", "#2ca58d", "#f2b134", "#d1495b", "#555555"]):
        v = dd[s].values; ax.bar(np.arange(x0, x0 + len(v)), v, color=col, width=.8, label=s); x0 += len(v) + 3
    ax.legend(frameon=False, fontsize=8, ncol=5); ax.set_title(f"{label}: RMSE per forecast day (MW)", loc="left", fontsize=10.5)
    ax.set_xticks([]); _style(ax); fig.tight_layout(); fig.savefig(out / "daily_rmse.png", dpi=110); plt.close(fig)
