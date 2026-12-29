"""One exclusive, re-entrant lock for every writer of the lake (daily runs, scheduler, ingest, submit).

Silver/gold partitions are rewritten read-modify-write, so two writers must never overlap. fcntl.flock serialises
processes; the RLock + depth counter makes the lock re-entrant inside one process (scheduler.tick → daily.main).
While held, PIPELINE_LOCK_HOLDER=<pid> is in the environment: subprocesses of the holder (the forecasters started by
pipeline.daily, which write the own load base to silver) inherit it and do not flock again, because the parent waits
for them and already serialises the lake. Any other process, or a child whose holder is gone, takes the flock.
"""
from __future__ import annotations
import contextlib
import fcntl
import os
import threading

from .lake import paths

_rlock = threading.RLock()
_depth = 0
_fh = None
ENV = "PIPELINE_LOCK_HOLDER"


def _held_by_ancestor() -> bool:
    pid = os.environ.get(ENV, "")
    if not pid.isdigit() or int(pid) == os.getpid():
        return False
    try:
        os.kill(int(pid), 0)                       # holder still alive → we are its subprocess
        return True
    except (ProcessLookupError, PermissionError):
        return False


@contextlib.contextmanager
def lock():
    global _depth, _fh
    with _rlock:                                   # other threads wait here; the owning thread re-enters
        if _depth == 0 and not _held_by_ancestor():
            p = paths.gold() / "pipeline.lock"
            p.parent.mkdir(parents=True, exist_ok=True)
            _fh = open(p, "w")
            fcntl.flock(_fh, fcntl.LOCK_EX)        # other processes wait here
            os.environ[ENV] = str(os.getpid())
        _depth += 1
        try:
            yield
        finally:
            _depth -= 1
            if _depth == 0 and _fh is not None:
                os.environ.pop(ENV, None)
                fcntl.flock(_fh, fcntl.LOCK_UN); _fh.close(); _fh = None
ENV = "PIPELINE_LOCK_HOLDER"


def _held_by_ancestor() -> bool:
    pid = os.environ.get(ENV, "")
    if not pid.isdigit() or int(pid) == os.getpid():
        return False
    try:
        os.kill(int(pid), 0)                       # holder still alive → we are its subprocess
        return True
    except (ProcessLookupError, PermissionError):
        return False
