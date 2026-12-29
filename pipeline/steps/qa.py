"""QA gate: findings per challenge; any 'block' finding makes that challenge unsubmittable for the run."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .. import challenges
from ..infoset import infoset
from ..lake import asof


@dataclass(frozen=True)
class Finding:
    level: str            # block | warn
    challenge_id: str
    rule: str
    detail: str

    def to_dict(self) -> dict:
        return asdict(self)


@lru_cache(maxsize=1)
def rules() -> dict:
    return yaml.safe_load((Path(__file__).parents[1] / "qa_rules.yaml").read_text())


def blocked(findings: list[Finding]) -> set[str]:
    return {f.challenge_id for f in findings if f.level == "block"}


def _freshness(cid: str, D: date) -> list[Finding]:
    spec = rules()["freshness"].get(cid)
    if not spec:
        return []
    until = infoset(cid, D).history_until
    out = []
    for sid in spec["series"]:
        s = asof.series(sid, until - pd.Timedelta(days=3), until)
        last = s.index.max() if len(s) else None
        if last is None or last < until - pd.Timedelta("1h"):        # last slot (15 min / 1 h) must be there
            out.append(Finding(spec["level"], cid, "freshness",
                               f"{sid} ends {last} but the information set allows data up to {until}"))
    return out


def check(D: date, forecasts: dict[str, np.ndarray], fallbacks: list[str] = (),
          previous: dict[str, np.ndarray] | None = None) -> list[Finding]:
    R, out = rules(), []
    n = len(challenges.slots(D))
    for cid, v in forecasts.items():
        target = challenges.get(cid)["target"]
        v = np.asarray(v, dtype=float)
        if len(v) != n:
            out.append(Finding("block", cid, "slots", f"{len(v)} values, {D} has {n} quarter-hours"))
            continue
        if not np.isfinite(v).all():
            out.append(Finding("block", cid, "finite", f"{int((~np.isfinite(v)).sum())} NaN/inf values"))
            continue
        b = R["bounds"][target]
        if v.min() < b["min"] or v.max() > b["max"]:
            out.append(Finding("block", cid, "bounds", f"range {v.min():.1f}…{v.max():.1f} outside [{b['min']}, {b['max']}]"))
        if target == "solar":
            hours = challenges.slots(D).tz_convert(challenges.TZ).hour
            night = np.isin(hours, R["solar_night"]["hours"])
            if (v[night] > R["solar_night"]["max_mw"]).any():
                out.append(Finding("block", cid, "solar_night", f"max {v[night].max():.0f} MW at night"))
        if previous and cid in previous and np.isfinite(previous[cid]).all():
            p = float(np.mean(previous[cid]))
            if abs(p) > 1e-9 and abs(v.mean() - p) / abs(p) > R["day_over_day_warn"]:
                out.append(Finding("warn", cid, "day_over_day", f"mean {v.mean():.1f} vs previous {p:.1f}"))
        out += _freshness(cid, D)
    for fb in fallbacks:
        out.append(Finding("warn", "*", "fallback", fb))
    return out
