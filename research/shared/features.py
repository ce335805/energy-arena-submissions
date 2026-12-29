"""
Feature table for the "brute force" models. One sample = one target day D.

    X_group[D] ∈ ℝᵐ   (per feature group)      Y[D] ∈ ℝ⁹⁶  (target)

Groups (so ablations are one line):
  calendar   weekday one-hot, sin/cos day-of-year, public-holiday share (D−1, D, D+1),
             school-holiday share, Dec-24 / Dec-31 flags            → 7+2+3+1+2 = 15
  weather    HDD(T) per slot, 96 values (oracle temperature, see weather.py)
  daylight   dark flag per slot, 96 values
  lags       Y[D−2], Y[D−7]  (192 values, all known at 18:00 on D−1)

"share" = fraction of the German population living in a state where it applies,
because holidays are regional (e.g. Epiphany only in BW/BY/ST).
"""
from __future__ import annotations
import numpy as np, pandas as pd
from . import data, weather, daylight, history

POP = {"BW": 11.2, "BY": 13.4, "BE": 3.8, "BB": 2.6, "HB": 0.7, "HH": 1.9, "HE": 6.4, "MV": 1.6,
       "NI": 8.1, "NW": 18.1, "RP": 4.1, "SL": 1.0, "SN": 4.1, "ST": 2.2, "SH": 3.0, "TH": 2.1}
T_BASE = 15.0


def _public_share(days: pd.DatetimeIndex) -> pd.Series:
    H = history.holidays(); tot = sum(POP.values()); out = pd.Series(0.0, index=days)
    for _, h in H.iterrows():
        if h.date not in out.index:
            continue
        states = POP.keys() if h.nationwide else [c.split("-")[1] for c in str(h.states).split(";") if c]
        out[h.date] = max(out[h.date], sum(POP.get(s, 0) for s in states) / tot)
    return out


def _school_share(days: pd.DatetimeIndex) -> pd.Series:
    S = history.school_holidays(); tot = sum(POP.values()); out = pd.Series(0.0, index=days)
    S = S.assign(code=S.state.str.split("-").str[1])
    S = S[S.code.isin(POP)]
    for _, h in S.iterrows():
        m = (days >= h.start) & (days <= h.end)
        out[m] += POP[h.code] / tot
    return out.clip(upper=1.0)


def build(refresh: bool = False, until=None) -> dict:
    """Returns dict(days, Y, groups={name: DataFrame/array}, names={group: [col names]}).
    until (date): extend the day index to this (future) target day; its Y rows stay NaN (live forecasting)."""
    Y = data.to_daily_matrix(history.load_long(refresh=refresh))
    if until is not None and until > Y.index[-1]:
        Y = Y.reindex(pd.date_range(Y.index[0], until, freq="D").date)
    days = pd.DatetimeIndex(pd.to_datetime(Y.index))
    Y.index = days

    pub = _public_share(days.union(days.shift(1, "D")))
    sch = _school_share(days)
    doy = days.dayofyear.values / 365.25 * 2 * np.pi
    cal = pd.DataFrame(index=days)
    for i, n in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]):
        cal[n] = (days.dayofweek == i).astype(float)
    cal["sin_doy"], cal["cos_doy"] = np.sin(doy), np.cos(doy)
    cal["pub_D"] = pub.reindex(days).values
    cal["pub_prev"] = pub.reindex(days - pd.Timedelta(days=1)).fillna(0).values
    cal["pub_next"] = pub.reindex(days + pd.Timedelta(days=1)).fillna(0).values
    cal["school"] = sch.values
    cal["dec24"] = ((days.month == 12) & (days.day == 24)).astype(float)
    cal["dec31"] = ((days.month == 12) & (days.day == 31)).astype(float)

    T = weather.to_daily_matrix_temp(history.temperature_long(refresh=refresh))
    T.index = pd.DatetimeIndex(pd.to_datetime(T.index))
    T = T.reindex(days.union(T.index))               # tomorrow's weather is available too
    HDD = np.maximum(0.0, T_BASE - T)
    DARK = daylight.dark_matrix(T.index.date); DARK.index = T.index

    lags = pd.concat({f"D-{k}": Y.shift(k) for k in (2, 7)}, axis=1)
    return {"days": days, "Y": Y,
            "calendar": cal, "weather": HDD.reindex(days), "daylight": DARK.reindex(days),
            "lags": lags, "T": T.reindex(days)}


def forecast_weather(F: dict) -> pd.DataFrame:
    """HDD matrix [day × 96] built from archived DAY-AHEAD temperature forecasts (previous_day1);
    hours without an archived forecast (2020, part of 2021) fall back to the actual temperature."""
    from . import weather_forecast
    A = history.temperature_long(refresh=False)
    fc = weather_forecast.load_dayahead().previous_day1.reindex(A.index)
    T = weather.to_daily_matrix_temp(fc.fillna(A))
    T.index = pd.DatetimeIndex(pd.to_datetime(T.index))
    return np.maximum(0.0, T_BASE - T.reindex(F["days"]))


if __name__ == "__main__":
    F = build()
    ok = F["Y"].notna().all(axis=1)
    print(f"days {F['days'][0].date()} → {F['days'][-1].date()}  complete target days: {ok.sum()}")
    for g in ("calendar", "weather", "daylight", "lags"):
        a = F[g]; print(f"{g:9s} shape {a.shape}  NaN cells: {int(a.isna().sum().sum())}")
    c = F["calendar"]
    print("\ncalendar summary:\n", c[["pub_D", "school", "dec24", "dec31"]].describe().loc[["mean", "max"]].round(3))
    for d in ("2025-12-24", "2025-12-25", "2026-01-06", "2026-10-03"):
        print(d, c.loc[d, ["pub_D", "pub_prev", "pub_next", "school"]].round(2).to_dict())
