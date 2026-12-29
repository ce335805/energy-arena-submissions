"""One exclusive, re-entrant lock for every writer of the lake (daily runs, scheduler, backfill, export, submit).

Silver/gold partitions are rewritten read-modify-write, so two writers must never overlap. fcntl.flock serialises
processes; the RLock + depth counter makes the lock re-entrant inside one process (scheduler.tick → daily.main).
"""
from __future__ import annotations
import contextlib
import fcntl
import threading

from .lake import paths

_rlock = threading.RLock()
_depth = 0
_fh = None


@contextlib.contextmanager
def lock():
    global _depth, _fh
    with _rlock:                                   # other threads wait here; the owning thread re-enters
        if _depth == 0:
            p = paths.gold() / "pipeline.lock"
            p.parent.mkdir(parents=True, exist_ok=True)
            _fh = open(p, "w")
            fcntl.flock(_fh, fcntl.LOCK_EX)        # other processes wait here
        _depth += 1
        try:
            yield
        finally:
            _depth -= 1
            if _depth == 0:
                fcntl.flock(_fh, fcntl.LOCK_UN); _fh.close(); _fh = None
