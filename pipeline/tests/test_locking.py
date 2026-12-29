"""The lake lock: re-entrant in a process, inherited by subprocesses of the holder, exclusive for everyone else."""
import os
import subprocess
import sys

import pytest

from pipeline.lake import paths
from pipeline.locking import lock

CHILD = "from pipeline.locking import lock\nwith lock():\n    print('got it')"


def _child(env):
    return subprocess.run([sys.executable, "-c", CHILD], cwd=paths.ROOT, env=env, capture_output=True, text=True,
                          timeout=10)


def test_subprocess_of_holder_does_not_deadlock(lake):
    with lock():
        assert os.environ["PIPELINE_LOCK_HOLDER"] == str(os.getpid())
        r = _child(dict(os.environ))
    assert r.stdout.strip() == "got it"
    assert "PIPELINE_LOCK_HOLDER" not in os.environ


def test_unrelated_process_waits_for_the_lock(lake):
    env = {k: v for k, v in os.environ.items() if k != "PIPELINE_LOCK_HOLDER"}
    with lock():
        with pytest.raises(subprocess.TimeoutExpired):
            subprocess.run([sys.executable, "-c", CHILD], cwd=paths.ROOT, env=env, timeout=3)


def test_stale_holder_pid_is_ignored(lake):
    env = dict(os.environ, PIPELINE_LOCK_HOLDER="999999")          # holder gone → take the lock normally
    assert _child(env).stdout.strip() == "got it"


def test_own_load_save_takes_the_lock(lake, monkeypatch):
    import pandas as pd
    import numpy as np
    sys.path.insert(0, str(paths.ROOT / "research"))
    from shared import own_load
    import pipeline.locking as L
    used = []
    real = L.lock

    def spy():
        used.append(1); return real()
    monkeypatch.setattr(L, "lock", spy)
    M = pd.DataFrame(np.ones((1, 96)), index=pd.DatetimeIndex(["2026-12-30"])); M.columns = range(96)
    own_load.save(M, pd.Timestamp("2026-12-29 16:00", tz="UTC"))
    assert used == [1]
