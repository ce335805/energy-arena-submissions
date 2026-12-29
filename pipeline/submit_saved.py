"""
Submit SAVED payloads (exactly what was reviewed) for one target day, after checking for each challenge that the
payload's target is the currently open target and its deadline has not passed.

    cd arena && ../energy-arena-participate/.venv/bin/python submit_saved.py 2026-12-29 [c2 c20 ...]

Auth: ARENA_API_KEY from energy-arena-participate/.env (sent as X-API-Key by the starter's submit script).
"""
import json, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

PIPELINE = Path(__file__).resolve().parent; REPO = PIPELINE.parent / "energy-arena-participate"
sys.path.insert(0, str(REPO))
from _challenge_catalog import get_active_challenge_lookup          # noqa: E402
from _starter_core import DEFAULT_API_BASE, _load_local_env_values  # noqa: E402

day, only = sys.argv[1], set(sys.argv[2:])
env = _load_local_env_values(); key = env.get("ARENA_API_KEY", "").strip()
api = env.get("ARENA_API_BASE_URL", DEFAULT_API_BASE).strip() or DEFAULT_API_BASE
op = get_active_challenge_lookup(api, arena_api_key=key or None)
log = open(PIPELINE / "logs" / "runs.jsonl", "a")
for f in sorted((PIPELINE / "payloads" / day).glob("c*.json")):
    if only and f.name.split("_")[0] not in only: continue
    p = json.loads(f.read_text()); cid = p["challenge_id"]; info = op.get(cid, {})
    nts, dl = info.get("next_target_start"), info.get("next_submission_deadline")
    if not nts or datetime.fromisoformat(p["target_start"]) != datetime.fromisoformat(nts) \
            or datetime.fromisoformat(dl) <= datetime.now(timezone.utc) or len(p["values"]) != 96:
        print(f"{f.name}: SKIP (open target {nts}, deadline {dl})"); continue
    r = subprocess.run([sys.executable, "submit_forecast_to_energy_arena.py", "--payload_path", str(f)],
                       cwd=REPO, capture_output=True, text=True)
    last = ((r.stdout + r.stderr).strip().splitlines() or [""])[-1]
    print(f"{f.name}: {last}")
    log.write(json.dumps({"at": datetime.now().isoformat(timespec="seconds"), "challenge": cid, "day": day,
                          "status": "submitted" if r.returncode == 0 and "OK" in last else "submit failed",
                          "detail": last}) + "\n")
