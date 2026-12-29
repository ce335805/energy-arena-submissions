"""Catch-up scheduler, called by launchd at 09:30, 13:00 and after wake/login (missed calendar events fire on wake).

For target day D = tomorrow (Europe/Berlin) and each target group it runs the daily pipeline once, if
    now < deadline − SAFETY   and   some challenge of the group has no QA-passed run for D yet.
It never submits; each run ends with a macOS notification (QA status + path of report.md).

    python -m pipeline.scheduler [--group price|rest]      (what launchd runs; plists in pipeline/schedule/)
"""
from __future__ import annotations
import contextlib
import fcntl
import subprocess
from datetime import timedelta

import pandas as pd

from . import challenges, manifest
from .lake import paths
from .infoset import infoset

SAFETY = pd.Timedelta("45min")
GROUPS = {"price": ["2"], "rest": ["20", "4", "6", "64"]}      # one daily run per group (different deadlines)


def _passed(D, cid: str) -> bool:
    return any(r.challenges.get(cid, {}).get("status") == "passed" for r in manifest.runs_for(D))


def due(now: pd.Timestamp, group: str):
    D = now.tz_convert(challenges.TZ).date() + timedelta(days=1)
    cids = GROUPS[group]
    deadline = min(infoset(c, D).deadline for c in cids)
    if now >= deadline - SAFETY or all(_passed(D, c) for c in cids):
        return None
    return D


def _run(D, cids):
    from . import daily
    return daily.main(D, targets=cids)


def _notify(text: str) -> None:
    safe = text.replace("\\", "/").replace('"', "'")
    subprocess.run(["osascript", "-e", f'display notification "{safe}" with title "Energy Arena pipeline"'], check=False)


@contextlib.contextmanager
def lock():
    """Exclusive lock across processes: both plists fire at login; ingest/export must not run concurrently."""
    p = paths.gold() / "scheduler.lock"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)              # blocks until the other tick is done
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def tick(now: pd.Timestamp | None = None, groups: list[str] | None = None, *, run_fn=_run, notify_fn=_notify) -> list[str]:
    with lock():                                   # due() is evaluated after waiting, so no double run
        return _tick(now or pd.Timestamp.now(tz="UTC"), groups, run_fn, notify_fn)


def _tick(now, groups, run_fn, notify_fn) -> list[str]:
    ran = []
    for g in groups or list(GROUPS):
        D = due(now, g)
        if D is None:
            continue
        ran.append(g)
        try:
            run = run_fn(D, GROUPS[g])
        except Exception as e:                     # notify, keep going with the next group
            notify_fn(f"{g} {D}: FAILED {type(e).__name__}: {e}"[:220])
            continue
        if run is None:
            notify_fn(f"{g} {D}: ran")
            continue
        st = ", ".join(f"{c} {v.get('status')}" for c, v in run.challenges.items())
        rep = next((s.detail.get("path") for s in run.steps if s.name == "report"), None) or "no report"
        notify_fn(f"{g} {D}: {run.status} ({st}) · {rep}")
    return ran


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="run due target groups for tomorrow")
    ap.add_argument("--group", choices=list(GROUPS), action="append", help="default: all groups")
    print(tick(groups=ap.parse_args().group) or "nothing due")
