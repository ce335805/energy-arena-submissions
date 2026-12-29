"""
Day-ahead price DE_LU (Arena challenge 2, point forecast, RMSE, €/MWh): features, protocol, evaluation, plots.

Information set = what is known at the auction deadline 12:00 on D−1 (Arena `next_submission_deadline`):
  prices      all quarter-hours up to the end of D−1 (D−1's auction cleared on D−2 ~12:45)
  load        ENTSO-E TSO day-ahead load forecast for D (published ≤ 10:00 D−1); with env PRICE_LOAD=own:
              our load model 16 Chronos base instead (shared/own_load.py, context ≤ D−2; caches *_ownload)
  solar/wind  our physics engines (solar/08_pvphys, wind/windphys) on archived Open-Meteo forecasts with an EARLIER
              cutoff than for the 18:00 challenges: day1 runs only for local hours ≤ 06:00 of D, day2 after
              (env WX_DAY1_LAST=6, caches *_wx6.pkl), × one least-squares gain each (fit before 2025-12-13)
  RL          residual load = load − solar − wind  (the merit-order x-axis)
  extra (ext=True, methods 04/05 and the "+" variants):
      gas_ttf, co2     last daily close on a trading date ≤ D−2 (D−1's close comes after 12:00)
      out_de, out_fr   unavailable generation capacity on D, MW per quarter-hour: REMIT outages announced before
                       10:00 D−1 or already running then (API has latest versions only → small leakage, see outage_matrix)
      nb_<zone>        neighbour day-ahead prices (FR NL BE AT CH CZ PL DK1 NO2) of D−1 and earlier (past only)
Target Y[D, k] = ENTSO-E day-ahead price, quarter-hour k (hourly products until 2025-09-30 are forward-filled).
Protocol: 4 validation blocks + test window (shared/protocol.py); training on days ≤ D−1.
"""
from __future__ import annotations
import json, os, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd

os.environ.setdefault("WX_DAY1_LAST", "6")
MODELS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODELS))
from shared import data, protocol, smard_gen, weather_forecast as wf   # noqa: E402

PRICE = Path(__file__).parent
ROOT = MODELS.parent
TZ = data.TZ
SETS = {**protocol.BLOCKS, "test": None}
START = pd.Timestamp("2024-03-02")
FIT_END = pd.Timestamp("2025-12-13")
NB = ["FR", "NL", "BE", "AT", "CH", "CZ", "PL", "DK_1", "NO_2"]
LOAD_SRC = os.environ.get("PRICE_LOAD", "tso")                      # "tso" (default) | "own"
SFX = "" if LOAD_SRC == "tso" else f"_{LOAD_SRC}load"               # cache / table name suffix


def _daily(s: pd.Series) -> pd.DataFrame:
    M = data.to_daily_matrix(s); M.index = pd.DatetimeIndex(pd.to_datetime(M.index)); return M


def _csv(name):
    """Legacy file name → series from the lake (kept as a name map so the call sites read unchanged)."""
    from shared import entsoe_data, lakeio
    if name == "da_price_entsoe.csv":
        return lakeio.series("price.da.DE_LU").rename("eur_mwh")
    if name == "load_forecast_entsoe.csv":                     # TSO forecast: research comparison variant only
        return entsoe_data.load_forecast()
    raise KeyError(name)


def _gain(P, Y, days):
    m = (days < FIT_END)[:, None] & np.isfinite(P) & np.isfinite(Y)
    return float((P[m] * Y[m]).sum() / (P[m] ** 2).sum())


# ── outages: as known at the cutoff ──────────────────────────────────────────────────────────────────────
def outage_matrix(zone: str, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Unavailable MW per quarter-hour of D as known at 10:00 local on D−1 (approximately).
    The API returns only the LATEST version of each REMIT message, not its revision history, so a strict
    "published ≤ cutoff" filter loses every outage that was revised later (≈ 90 % of French nuclear capacity).
    Rule used: an outage counts if it was announced before the cutoff OR had already started by then (REMIT
    obliges publication within 1 h). Residual leakage: later revisions of the size / end date of ongoing outages."""
    from shared import market_data
    d = market_data.outages(zone)
    d = d[np.isfinite(d.nominal_power) & np.isfinite(d.avail_qty)].copy()
    d["un"] = (d.nominal_power - d.avail_qty).clip(lower=0)
    d["cancel"] = d.docstatus.str.contains("A09|A13|ancel|ithdraw", na=False)
    d = d.sort_values("created")
    st, en = d.start.values.astype("datetime64[ns]").astype(np.int64), d.end.values.astype("datetime64[ns]").astype(np.int64)
    cr = d.created.values.astype("datetime64[ns]").astype(np.int64)
    out = np.full((len(days), 96), np.nan)
    for i, D in enumerate(days):
        t0 = pd.Timestamp(D, tz=TZ); t1 = t0 + pd.Timedelta(days=1)
        cut = (t0 - pd.Timedelta(hours=14)).value                         # D−1 10:00 local
        m = ((cr <= cut) | (st <= cut)) & (st < t1.value) & (en > t0.value)   # announced OR already running at cutoff
        if not m.any():
            continue
        g = d[m]
        g = g[~g.cancel]
        q = pd.date_range(t0, t1, freq="15min", inclusive="left")
        if len(q) != 96:                                                  # DST days: use the 96-slot wall clock
            q = pd.DatetimeIndex([t0 + pd.Timedelta(minutes=15 * k) for k in range(96)])
        mid = (q + pd.Timedelta(minutes=7.5)).asi8
        gs, ge = g.start.values.astype("datetime64[ns]").astype(np.int64), g.end.values.astype("datetime64[ns]").astype(np.int64)
        A = (gs[None, :] <= mid[:, None]) & (ge[None, :] > mid[:, None])
        out[i] = A.astype(float) @ g.un.values
    return pd.DataFrame(out, index=days)


# ── feature dict ─────────────────────────────────────────────────────────────────────────────────────────
def build(ext: bool = False, refresh: bool = False, until=None) -> dict:
    """until (date): extend the day index to this future target day (live forecasting; its Y row stays NaN)."""
    cache = PRICE / "cache"; p = cache / f"features{'_ext' if ext else ''}{SFX}.pkl"
    if p.exists() and not refresh:
        return pickle.loads(p.read_bytes())
    if ext:
        F = build(False)
    else:
        t0 = time.time()
        rd = lambda q: pickle.loads((MODELS / q).read_bytes())                # cached physics / features pickles
        Yp = _daily(_csv("da_price_entsoe.csv"))
        last = Yp.index[-1] if until is None else max(Yp.index[-1], pd.Timestamp(until))
        days = pd.date_range(START, last); Y = Yp.reindex(days)
        if LOAD_SRC == "own":
            from shared import own_load
            L = own_load.daily(days)
        else:
            L = _daily(_csv("load_forecast_entsoe.csv")).reindex(days)
        Sp = pickle.loads((MODELS / "solar" / "08_pvphys" / "cache" / f"phys{wf.wx_suffix()}.pkl").read_bytes())["M"]["P"]
        Sp = Sp.reindex(days); Ys = _daily(smard_gen.series("solar", refresh=False)).reindex(days)
        g = {"solar": _gain(Sp.values, Ys.values, days)}; parts = {"solar": g["solar"] * Sp}
        for k in ["onshore", "offshore"]:
            Pk = rd(f"wind/{k}/cache/phys_s1{wf.wx_suffix()}.pkl")["P"].reindex(days)
            Yk = rd(f"wind/{k}/cache/features.pkl")["Y"].reindex(days)
            g[k] = _gain(Pk.values, Yk.values, days); parts[k] = g[k] * Pk
        from shared import features as lf
        cal = pd.DataFrame({f"dow{j}": (days.dayofweek == j).astype(float) for j in range(7)}, index=days)
        cal["pub"] = lf._public_share(days).reindex(days).fillna(0).values
        F = {"days": days, "Y": Y, "load": L, "solar": parts["solar"], "wind_on": parts["onshore"],
             "wind_off": parts["offshore"], "gains": g, "cal": cal}
        F["wind"] = F["wind_on"] + F["wind_off"]; F["rl"] = L - F["solar"] - F["wind"]
        print(f"price features: {len(days)} days {days[0].date()} → {days[-1].date()}, gains "
              f"{ {k: round(v, 3) for k, v in g.items()} } ({time.time() - t0:.0f} s)", flush=True)
    if ext:
        from shared import market_data
        days = F["days"]; t0 = time.time()
        fu = market_data.fuel()
        for k in ["gas_ttf", "co2"]:                                         # close of a trading date ≤ D−2
            s = fu[k].dropna(); s.index = s.index + pd.Timedelta(days=2)
            F[k] = s.reindex(days.union(s.index)).ffill().reindex(days)
        F["out_de"] = outage_matrix("DE_LU", days); F["out_fr"] = outage_matrix("FR", days)
        nb = market_data.neighbour_prices()
        for z in NB:                                                         # hourly → quarter-hour matrix (same day)
            q = nb[z].resample("15min").ffill().reindex(pd.date_range(nb.index[0], nb.index[-1] + pd.Timedelta(minutes=45), freq="15min", tz="UTC")).ffill()
            F[f"nb_{z}"] = _daily(q).reindex(days)
        print(f"extended features ({time.time() - t0:.0f} s)", flush=True)
    cache.mkdir(parents=True, exist_ok=True); p.write_bytes(pickle.dumps(F))
    return F


def shift(M: np.ndarray, k: int) -> np.ndarray:
    """Row shift by k days (value of day D−k at row D)."""
    out = np.full_like(M, np.nan, dtype=float); out[k:] = M[:-k]; return out


def hourly(M: np.ndarray) -> np.ndarray:
    return M.reshape(len(M), 24, 4).mean(-1)


def train_mask(F, D: pd.Timestamp, ok=None, window: int | None = None) -> np.ndarray:
    """Days usable for training at forecast day D: ≤ D−1 (and ≥ D−window), target complete."""
    days = F["days"]; m = (days <= D - pd.Timedelta(days=1)) & np.isfinite(F["Y"].values).all(1)
    if window:
        m &= days > D - pd.Timedelta(days=window + 1)
    return m if ok is None else m & ok


class Refit:
    def __init__(self, fit, every: int = 1):
        self.fit, self.every, self.D, self.m = fit, every, None, None

    def __call__(self, D):
        if self.D is None or (D - self.D).days >= self.every:
            self.m, self.D = self.fit(D), D
        return self.m


# ── evaluation (same structure as wind/common.py; no clipping: prices can be negative) ──────────────────
def set_days(name: str) -> list[pd.Timestamp]:
    ds = protocol.TEST if name == "test" else protocol.block_days(protocol.BLOCKS[name])
    return [pd.Timestamp(d) for d in ds]


def _rmse(e) -> float:
    return float(np.sqrt(np.mean(np.square(e))))


def _run_set(make, F, name):
    t0 = time.time(); f = make(); rows = []
    for D in set_days(name):
        y = F["Y"].loc[D].values
        if not np.isfinite(y).all(): continue
        yh = np.asarray(f(D), dtype=float)
        assert yh.shape == (96,) and np.isfinite(yh).all(), f"{name} {D}: bad forecast"
        rows.append(pd.DataFrame({"set": name, "day": D.date(), "slot": np.arange(96), "actual": y, "forecast": yh}))
    return name, pd.concat(rows), time.time() - t0


def run_sets(make, F, sets, n_jobs=5, threads=10):
    if n_jobs == 1:
        out = [_run_set(make, F, s) for s in sets]
    else:
        from joblib import Parallel, delayed, parallel_config
        n = min(n_jobs, len(sets))
        with parallel_config(backend="loky", inner_max_num_threads=max(1, threads // n)):
            out = Parallel(n_jobs=n)(delayed(_run_set)(make, F, s) for s in sets)
    return {s: r for s, r, _ in out}, {s: t for s, _, t in out}


def scores(res):
    out = {s: _rmse(r.forecast - r.actual) for s, r in res.items()}
    val = [s for s in res if s != "test"]
    if len(val) == 4:
        out["val_long"] = float(np.sqrt(np.mean([out[s] ** 2 for s in val])))
    return out


def val_score(make, F, n_jobs=4, threads=10):
    res, _ = run_sets(make, F, list(protocol.BLOCKS), n_jobs, threads); return scores(res)


def final(name, make, F, out: Path, n_jobs=5, threads=10, extra=None):
    t0 = time.time(); res, secs = run_sets(make, F, list(SETS), n_jobs, threads); wall = time.time() - t0
    R = pd.concat(res.values(), ignore_index=True); R["error"] = R.forecast - R.actual
    sc = scores(res); te = R[R.set == "test"]; va = R[R.set != "test"]
    summ = {"method": name, **{k: round(v, 2) for k, v in sc.items()},
            "val_mae": round(float(va.error.abs().mean()), 2), "test_mae": round(float(te.error.abs().mean()), 2),
            "test_bias": round(float(te.error.mean()), 2),
            "val_r2": round(float(1 - (va.error ** 2).sum() / ((va.actual - va.actual.mean()) ** 2).sum()), 4),
            "test_r2": round(float(1 - (te.error ** 2).sum() / ((te.actual - te.actual.mean()) ** 2).sum()), 4),
            "eval_wall_s": round(wall, 1), **(extra or {})}
    out.mkdir(parents=True, exist_ok=True)
    R.to_csv(out / "forecasts.csv", index=False); (out / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
    plot_method(R, summ, out); print(json.dumps(summ, default=str), flush=True)
    return summ


BLUE, ORANGE, GREY, GRID = "#257de0", "#f47230", "#666666", "#e6e6e6"


def _style(ax):
    ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
    ax.tick_params(colors=GREY, labelsize=8); ax.axhline(0, color=GREY, lw=.6)


def plot_method(R, summ, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(5, 1, figsize=(14, 15))
    for ax, s in zip(axes, SETS):
        d = R[R.set == s]; t = pd.to_datetime(d.day) + pd.to_timedelta(d.slot * 15, unit="min")
        ax.plot(t, d.actual, color=BLUE, lw=1, label="actual"); ax.plot(t, d.forecast, color=ORANGE, lw=1, label="forecast")
        ax.set_title(f"{s} · RMSE {summ.get(s, np.nan):.1f} €/MWh", loc="left", fontsize=10.5); _style(ax)
    axes[0].legend(frameon=False, fontsize=9, ncol=2, loc="upper right")
    fig.suptitle(f"DE-LU day-ahead price: {summ['method']} · val_long {summ.get('val_long', np.nan):.1f} · "
                 f"test {summ['test']:.1f} €/MWh", x=.01, ha="left", fontsize=12)
    fig.tight_layout(); fig.savefig(out / "curves_all_windows.png", dpi=110); plt.close(fig)


# ── design tensor (n_days, 96, p) for LEAR / GBDT ────────────────────────────────────────────────────────
def design(F, ext: bool = False) -> tuple[np.ndarray, list[str]]:
    n = len(F["days"]); P = F["Y"].values; b = lambda v: np.broadcast_to(np.asarray(v, float)[:, None], (n, 96))
    P1 = shift(P, 1); RL = F["rl"].values / 1e3
    cols = {"p_d1": P1, "p_d2": shift(P, 2), "p_d3": shift(P, 3), "p_d7": shift(P, 7),
            **{f"p_d1_h{h:02d}": b(hourly(P1)[:, h]) for h in range(24)},
            "p_d1_min": b(P1.min(1)), "p_d1_max": b(P1.max(1)), "p_d1_mean": b(P1.mean(1)), "p_d1_last": b(P1[:, -1]),
            "load": F["load"].values / 1e3, "solar": F["solar"].values / 1e3, "wind": F["wind"].values / 1e3, "rl": RL,
            "rl_mean": b(RL.mean(1)), "rl_max": b(RL.max(1)), "rl_min": b(RL.min(1)),
            "rl_d1": shift(RL, 1), "rl_d7": shift(RL, 7),
            **{c: b(F["cal"][c].values) for c in F["cal"]}}
    if ext:
        cols.update({"gas": b(F["gas_ttf"].values), "co2": b(F["co2"].values),
                     "out_de": F["out_de"].values / 1e3, "out_fr": F["out_fr"].values / 1e3,
                     **{f"nb_{z}_d1": b(shift(F[f"nb_{z}"].values, 1).mean(1)) for z in NB},
                     "nb_FR_d1_k": shift(F["nb_FR"].values, 1)})
    return np.stack([np.asarray(v, float) for v in cols.values()], -1), list(cols)


def design_ok(X: np.ndarray) -> np.ndarray:
    return np.isfinite(X).all((1, 2))


def upsample(v48: np.ndarray) -> np.ndarray:
    """(n, 48) hourly means of D−1 (actual) and D (forecast) → (n, 96) quarter-hours of D (mean-preserving cubic
    spline of the cumulative sum, as wind/load)."""
    from scipy.interpolate import CubicSpline
    X = np.arange(0, 193, 4); Cs = np.concatenate([np.zeros((len(v48), 1)), np.cumsum(v48 * 4, 1)], 1)
    return np.diff(CubicSpline(X, Cs, axis=1, bc_type="not-a-knot")(np.arange(193)), axis=1)[:, 96:]


def mlp_fit(X, Y, alpha, seeds=3, hidden=(128,)):
    """Standardise X and Y, fit `seeds` sklearn MLPs, predict = mean over seeds."""
    from sklearn.neural_network import MLPRegressor
    mu, sd = X.mean(0), X.std(0) + 1e-6; tm, ts = Y.mean(0), Y.std(0) + 1e-6
    nets = [MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha, max_iter=400, random_state=s, early_stopping=True,
                         validation_fraction=.15, n_iter_no_change=20, learning_rate_init=1e-3).fit((X - mu) / sd, (Y - tm) / ts)
            for s in range(seeds)]
    return lambda x: np.mean([n.predict(((x - mu) / sd)[None])[0] for n in nets], 0) * ts + tm
