"""Score every stored forecast whose target day is complete in clean truth → gold/scores/part.parquet.

Truth = the silver series named in challenges.yaml `truth` (latest values, cutoff=None). A day is scored only when
all its quarter-hours (92/96/100) are present. Scores are derived data: each call recomputes and rewrites the table.

    python -m pipeline.steps.score
"""
from __future__ import annotations
from datetime import date

import numpy as np
import pandas as pd

from .. import challenges, forecast_store, manifest
from ..lake import asof, paths, store

COLUMNS = ["run_id", "challenge_id", "D", "submitted", "hindcast", "rmse", "mae", "bias", "r2", "truth_source"]


def _path():
    return paths.gold() / "scores" / "part.parquet"


def read() -> pd.DataFrame:
    p = _path()
    return pd.read_parquet(p) if p.exists() else pd.DataFrame(columns=COLUMNS)


def metrics(p: np.ndarray, y: np.ndarray) -> dict:
    e = p - y
    sst = ((y - y.mean()) ** 2).sum()
    return {"rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.abs(e).mean()), "bias": float(e.mean()),
            "r2": float(1 - (e ** 2).sum() / sst) if sst > 0 else float("nan")}


def _submitted() -> set[tuple[str, str, str]]:
    from ..submit import read_submissions
    s = read_submissions()
    if s.empty:
        return set()
    ok = s[(s.http_status >= 200) & (s.http_status < 300)]
    return set(zip(ok.run_id, ok.challenge_id.astype(str), ok.D))


def run(today: date | None = None) -> pd.DataFrame:
    today = today or pd.Timestamp.now(tz=challenges.TZ).date()
    fc = forecast_store.read_all()
    rows = []
    if not fc.empty:
        sub = _submitted()
        fc = fc[fc.D < today.isoformat()]
        for (cid, D), g in fc.groupby(["challenge_id", "D"]):
            truth = challenges.get(cid)["truth"]
            t = challenges.slots(date.fromisoformat(D))
            y = asof.series(truth, t[0], t[-1] + pd.Timedelta("15min")).reindex(t).to_numpy(dtype=float)
            if not np.isfinite(y).all():
                continue                                   # truth day incomplete → try again tomorrow
            hind = {r.run_id for r in manifest.runs_for(date.fromisoformat(D)) if r.hindcast}
            for run_id, r in g.groupby("run_id"):
                p = r.sort_values("target_time").value.to_numpy(dtype=float)
                rows.append({"run_id": run_id, "challenge_id": str(cid), "D": D,
                             "submitted": (run_id, str(cid), D) in sub, "hindcast": run_id in hind, **metrics(p, y), "truth_source": truth})
    out = pd.DataFrame(rows, columns=COLUMNS).sort_values(["D", "challenge_id", "run_id"], ignore_index=True)
    store.atomic_write_parquet(out, _path())
    return out


if __name__ == "__main__":
    s = run()
    print(s.tail(20).to_string(index=False) if len(s) else "nothing to score yet")
