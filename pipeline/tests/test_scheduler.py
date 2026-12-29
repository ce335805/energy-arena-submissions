from datetime import date

import numpy as np
import pandas as pd

from pipeline import daily, scheduler
from pipeline.tests import test_submit

BERLIN = "Europe/Berlin"


def _tick(now):
    calls, notes = [], []
    groups = scheduler.tick(pd.Timestamp(now, tz=BERLIN), run_fn=lambda D, cids: calls.append((D, cids)) or None,
                            notify_fn=notes.append)
    return groups, calls, notes


def test_catchup_runs_when_before_deadline(lake):
    groups, calls, notes = _tick("2026-12-29 09:30")       # wake-up catch-up: both groups still open
    assert groups == ["price", "rest"]
    assert calls == [(date(2026, 12, 30), ["2"]), (date(2026, 12, 30), ["20", "4", "6", "64"])]
    assert len(notes) == 2


def test_catchup_skips_after_deadline(lake):
    groups, calls, _ = _tick("2026-12-29 11:20")           # price deadline 12:00 − 45 min safety = 11:15
    assert groups == ["rest"] and [c for _, c in calls] == [["20", "4", "6", "64"]]
    groups, calls, _ = _tick("2026-12-29 17:20")
    assert groups == [] and calls == []


def test_no_second_run_if_passed_run_exists(lake):
    test_submit._history(lake)
    daily.main(test_submit.D, targets=["2"], steps=["predict", "qa"], forecasters={"2": lambda D: np.full(96, 80.0)})
    groups, calls, _ = _tick("2026-12-29 09:30")
    assert groups == ["rest"]


def test_notification_names_status_and_report(lake):
    test_submit._history(lake)
    run_fn = lambda D, cids: daily.main(D, targets=cids, steps=["predict", "qa", "report"],
                                        forecasters={c: (lambda D: np.full(96, 80.0)) for c in cids})
    notes = []
    scheduler.tick(pd.Timestamp("2026-12-29 11:00", tz=BERLIN), groups=["price"], run_fn=run_fn, notify_fn=notes.append)
    assert "passed" in notes[0] and "report.md" in notes[0]


def test_ticks_are_serialised_by_lock(lake):
    import threading
    calls = []
    with scheduler.lock():
        t = threading.Thread(target=lambda: scheduler.tick(pd.Timestamp("2026-12-29 09:30", tz=BERLIN), groups=["price"],
                                                           run_fn=lambda D, c: calls.append(c), notify_fn=lambda _: None))
        t.start(); t.join(0.5)
        assert calls == [] and t.is_alive()              # waits while another tick holds the lock
    t.join(5)
    assert calls == [["2"]]
