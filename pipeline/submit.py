"""Manual submit: send stored forecasts of QA-passed runs to Energy Arena, after a summary and an explicit [y/N].

    python -m pipeline.submit --date 2026-12-30 [--targets load solar] [--run RUN_ID]

Per challenge it picks the latest run whose status for that challenge is 'passed' (or the given --run), and
refuses: blocked/failed runs, targets past their deadline, and targets the Arena does not currently have open for D.
The payload is built from the forecast store (no recomputation). Every POST is recorded in gold/submissions/.
There is deliberately no --yes flag.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from datetime import date

import pandas as pd

from . import challenges, forecast_store, manifest
from .dispatch import payload_from_values
from .infoset import infoset
from .lake import env, paths, store

API_BASE = "https://api.energy-arena.org"          # = starter's _starter_core.DEFAULT_API_BASE
TRANSIENT = {429, 502, 503, 504}


# ── injectable I/O (tests replace these) ──────────────────────────────────────────────────────────────────
def _key() -> str:
    k = env.get("ARENA_API_KEY")
    if not k:
        raise SystemExit("ARENA_API_KEY missing (env or energy-arena-participate/.env)")
    return k


def _starter(module: str):
    """Import a module of the starter repo (energy-arena-participate/), which is not a package on sys.path."""
    import importlib
    starter = str(paths.ROOT / "energy-arena-participate")
    if starter not in sys.path:
        sys.path.append(starter)
    return importlib.import_module(module)


def _lookup() -> dict:
    """Active challenges keyed by id, via the starter (next_target_start, next_submission_deadline)."""
    return _starter("_challenge_catalog").get_active_challenge_lookup(
        env.get("ARENA_API_BASE_URL") or API_BASE, arena_api_key=_key())


def _post(payload: dict, key: str) -> tuple[int, dict]:
    import requests
    url = f"{(env.get('ARENA_API_BASE_URL') or API_BASE).rstrip('/')}/api/v1/submissions"
    resp = None
    for delay in [0, 5, 15, 30]:
        time.sleep(delay)
        try:
            resp = requests.post(url, json=payload, headers={"X-API-Key": key, "Content-Type": "application/json"},
                                 timeout=30)
        except requests.RequestException as e:
            last = (0, {"detail": type(e).__name__})
            continue
        if resp.status_code not in TRANSIENT:
            break
    if resp is None:
        return last
    try:
        body = resp.json()
    except ValueError:
        body = {"detail": resp.text[:200]}
    return resp.status_code, body if isinstance(body, dict) else {"detail": str(body)[:200]}


# ── selection ─────────────────────────────────────────────────────────────────────────────────────────────
def select(D: date, cid: str, run_id: str | None = None) -> tuple[manifest.Run | None, str]:
    """(run, '') if submittable, else (None, reason)."""
    runs = [r for r in manifest.runs_for(D) if cid in r.challenges]
    if run_id:
        runs = [r for r in runs if r.run_id == run_id]
        if not runs:
            return None, f"run {run_id} has no forecast for challenge {cid}"
    passed = [r for r in runs if r.challenges[cid].get("status") == "passed"]
    if passed:
        return passed[-1], ""
    if not runs:
        return None, "no run for this day"
    return None, f"latest run {runs[-1].run_id} is {runs[-1].challenges[cid].get('status')}"


def _record(row: dict) -> None:
    from .locking import lock
    with lock():
        _record_locked(row)


def _record_locked(row: dict) -> None:
    p = paths.gold() / "submissions" / "part.parquet"
    old = pd.read_parquet(p) if p.exists() else pd.DataFrame()
    store.atomic_write_parquet(pd.concat([old, pd.DataFrame([row])], ignore_index=True) if len(old) else
                               pd.DataFrame([row]), p)


def read_submissions() -> pd.DataFrame:
    p = paths.gold() / "submissions" / "part.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def submit(D: date, targets: list[str] | None = None, run_id: str | None = None, *, now: pd.Timestamp | None = None,
           input_fn=input, print_fn=print, post_fn=_post, lookup_fn=_lookup, key_fn=_key) -> list[dict]:
    from .daily import resolve_targets
    now = now or pd.Timestamp.now(tz="UTC")
    cids = resolve_targets(targets) if targets else sorted({c for r in manifest.runs_for(D) for c in r.challenges},
                                                           key=lambda c: daily_order(c))
    open_ = lookup_fn()
    todo, lines = [], []
    for cid in cids:
        name = challenges.get(cid)["target"]
        run, why = select(D, cid, run_id)
        dl = infoset(cid, D).deadline
        info = open_.get(cid)
        if not why and now >= dl:
            why = f"deadline passed ({dl.tz_convert(challenges.TZ):%Y-%m-%d %H:%M})"
        if not why and (info is None or pd.Timestamp(info["next_target_start"]) != pd.Timestamp(D, tz=challenges.TZ)):
            why = f"not open for {D} on the Arena" + (f" (next target {info['next_target_start']})" if info else "")
        if why:
            lines.append(f"  skip {cid:>3} {name:<14} {why}")
            continue
        try:
            values = forecast_store.load_forecast(D, cid, run.run_id).to_numpy()
            payload = payload_from_values(cid, D, values)
        except (LookupError, RuntimeError) as e:          # e.g. forecast row lost: skip this one, keep the others
            lines.append(f"  skip {cid:>3} {name:<14} {e}")
            continue
        left = (dl - now).total_seconds() / 3600
        warns = sum(1 for f in run.findings if f.get("challenge_id") == cid and f.get("level") == "warn")
        lines.append(f"  send {cid:>3} {name:<14} run {run.run_id}  QA passed ({warns} warn)  n={len(values)}  mean {values.mean():>10,.1f}  "
                     f"min {values.min():>10,.1f}  max {values.max():>10,.1f}  deadline in {left:.1f} h")
        todo.append((cid, run, payload))
    print_fn(f"Submission for target day {D}:")
    for line in lines:
        print_fn(line)
    if not todo:
        print_fn("Nothing to submit.")
        return []
    if input_fn(f"Submit these {len(todo)} forecasts? [y/N] ").strip().lower() not in ("y", "yes"):
        print_fn("Aborted, nothing sent.")
        return []
    key, rows = key_fn(), []
    for cid, run, payload in todo:
        status, body = post_fn(payload, key)
        sid = body.get("submission_id")
        row = {"submitted_at": pd.Timestamp.now(tz="UTC"), "run_id": run.run_id, "challenge_id": cid,
               "D": D.isoformat(), "submission_id": None if sid is None else str(sid), "http_status": int(status),
               "detail": "" if 200 <= status < 300 else str(body.get("detail", ""))[:300]}
        _record(row)
        rows.append(row)
        print_fn(f"  {cid:>3}: " + (f"OK submission_id={sid}" if 200 <= status < 300 else f"FAILED HTTP {status} {row['detail']}"))
    return rows


def daily_order(cid: str) -> int:
    from .daily import ORDER
    return ORDER.index(cid) if cid in ORDER else len(ORDER)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--date", required=True, help="target day YYYY-MM-DD")
    ap.add_argument("--targets", nargs="*", help="challenge ids or names (default: all with a run that day)")
    ap.add_argument("--run", help="submit this run instead of the latest passed one")
    a = ap.parse_args(argv)
    rows = submit(date.fromisoformat(a.date), a.targets, a.run)
    return 0 if all(200 <= r["http_status"] < 300 for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
