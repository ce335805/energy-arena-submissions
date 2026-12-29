from datetime import date

import numpy as np
import pandas as pd
import pytest

from pipeline import daily, submit
from pipeline.lake import catalog, store
from pipeline.tests import test_daily
from pipeline.tests.helpers import ts_rows

D = date(2026, 12, 30)
BEFORE = pd.Timestamp("2026-12-29 10:00", tz="UTC")        # before both deadlines
KEY = "sk-test-SECRET-1234567890"


def _history(lake):
    test_daily._history(lake)                              # load + solar actuals
    n = int((pd.Timestamp("2026-12-30", tz="Europe/Berlin").tz_convert("UTC") - pd.Timestamp("2026-12-20", tz="UTC")) / pd.Timedelta("15min"))
    store.append_timeseries(catalog.get("price.da.DE_LU").table,
                            ts_rows(series="price.da.DE_LU", start="2026-12-20", n=n, values=np.full(n, 80.0)))


def _run(lake, values):
    return daily.main(D, targets=list(values), steps=["predict", "qa"],
                      forecasters={c: (lambda D, v=v: np.full(96, v)) for c, v in values.items()})


def _open(cids):
    start = pd.Timestamp(D, tz="Europe/Berlin").isoformat()
    return {c: {"next_target_start": start, "next_submission_deadline": "2026-12-29T17:00:00+00:00"} for c in cids}


class Post:
    def __init__(self):
        self.calls = []

    def __call__(self, payload, key):
        self.calls.append(payload)
        return 201, {"submission_id": 900 + len(self.calls)}


def _submit(post, answer="y", now=BEFORE, targets=None, run_id=None):
    out = []
    rows = submit.submit(D, targets=targets, run_id=run_id, now=now, input_fn=lambda _: answer, print_fn=out.append,
                         post_fn=post, lookup_fn=lambda: _open(["20", "4", "2"]), key_fn=lambda: KEY)
    return rows, "\n".join(map(str, out))


def test_submit_selects_latest_passed_run(lake):
    _history(lake)
    a = _run(lake, {"20": 50_000.0})
    b = _run(lake, {"20": -1.0})                          # later but blocked by QA
    post = Post()
    rows, _ = _submit(post, targets=["20"])
    assert len(post.calls) == 1 and post.calls[0]["values"][0] == 50_000.0
    assert rows[0]["run_id"] == a.run_id and b.challenges["20"]["status"] == "blocked"


def test_submit_refuses_blocked_run(lake):
    _history(lake)
    b = _run(lake, {"20": -1.0})
    post = Post()
    rows, out = _submit(post, targets=["20"], run_id=b.run_id)
    assert post.calls == [] and rows == [] and "blocked" in out


def test_submit_refuses_after_deadline(lake):
    _history(lake)
    r = _run(lake, {"20": 50_000.0, "2": 40.0})
    assert r.challenges["2"]["status"] == "passed"         # refused for the deadline, not for QA
    post = Post()
    _submit(post, now=pd.Timestamp("2026-12-29 12:00", tz="UTC"))     # price closed (11:00 UTC), load open
    assert [p["challenge_id"] for p in post.calls] == ["20"]


def test_submit_requires_confirmation(lake):
    _history(lake)
    _run(lake, {"20": 50_000.0})
    post = Post()
    rows, out = _submit(post, answer="n")
    assert post.calls == [] and rows == [] and "aborted" in out.lower()


def test_api_key_never_in_output(lake, capsys):
    _history(lake)
    _run(lake, {"20": 50_000.0})
    _, out = _submit(Post())
    cap = capsys.readouterr()
    assert KEY not in out and KEY not in cap.out and KEY not in cap.err
    assert "QA passed" in out and "deadline in" in out    # summary table shows QA status and countdown


def test_submission_recorded(lake):
    _history(lake)
    r = _run(lake, {"20": 50_000.0})
    _submit(Post())
    s = submit.read_submissions()
    assert s[["run_id", "challenge_id", "D", "submission_id", "http_status"]].values.tolist() == [[r.run_id, "20", "2026-12-30", "901", 201]]


def test_refuses_target_not_open(lake):
    _history(lake)
    _run(lake, {"64": 5_000.0})
    post = Post()
    rows, out = _submit(post)                             # lookup has no '64'
    assert post.calls == [] and "not open" in out


def test_starter_modules_importable_for_real_lookup():
    """Regression: `python -m pipeline.submit` crashed with ModuleNotFoundError: _challenge_catalog (2026-12-29)."""
    import subprocess, sys
    code = "from pipeline import submit; m = submit._starter('_challenge_catalog'); print(callable(m.get_active_challenge_lookup))"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=submit.paths.ROOT)
    assert r.stdout.strip() == "True", r.stderr[-300:]
