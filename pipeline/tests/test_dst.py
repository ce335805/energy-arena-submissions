"""DST payload rules from the starter README: spring 92 values (local 02:00–02:45 skipped), autumn 100 values
(02:00–02:45 reused for both occurrences), ordinary days 96."""
from datetime import date

import numpy as np

from pipeline import dispatch

GRID = np.arange(96, dtype=float)            # value = slot index on the 96-slot local grid


def test_payload_dst_spring_has_92_values():
    p = dispatch.payload_from_values("20", date(2027, 3, 28), GRID)
    assert len(p["values"]) == 92
    assert p["values"][:8] == list(GRID[:8]) and p["values"][8] == 12.0          # 02:00–02:45 (slots 8–11) skipped


def test_payload_dst_autumn_has_100_values():
    p = dispatch.payload_from_values("20", date(2027, 10, 31), GRID)
    assert len(p["values"]) == 100
    assert p["values"][8:16] == [8.0, 9.0, 10.0, 11.0, 8.0, 9.0, 10.0, 11.0]      # repeated hour reused
    assert p["values"][-1] == 95.0


def test_payload_normal_day_96():
    p = dispatch.payload_from_values("4", date(2026, 12, 30), GRID)
    assert p["values"] == list(GRID) and p["challenge_id"] == "4"


def test_target_start_is_local_midnight_iso():
    assert dispatch.payload_from_values("20", date(2026, 12, 30), GRID)["target_start"] == "2026-12-30T00:00:00+01:00"
    assert dispatch.payload_from_values("20", date(2027, 7, 1), GRID)["target_start"] == "2027-07-01T00:00:00+02:00"


def test_values_already_on_local_grid_pass_through():
    assert len(dispatch.to_local_slots(np.zeros(92), date(2027, 3, 28))) == 92


def test_wrong_length_rejected():
    import pytest
    with pytest.raises(ValueError):
        dispatch.to_local_slots(np.zeros(95), date(2026, 12, 30))


def test_dispatch_importable_as_top_level_module_like_run_py():
    import subprocess, sys
    from pathlib import Path
    pipe = Path(__file__).resolve().parents[1]
    code = "import dispatch, numpy as np; from datetime import date; print(len(dispatch.payload_from_values('20', date(2027, 3, 28), np.arange(96))['values']))"
    r = subprocess.run([sys.executable, "-c", code], cwd=pipe, capture_output=True, text=True, env={"PYTHONPATH": ""})
    assert r.stdout.strip() == "92", r.stderr[-300:]
