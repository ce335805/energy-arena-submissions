"""
Daily runner: build payloads for the point challenges and save them to pipeline/payloads/<target day>/.
DRY RUN by default; sending needs --submit.

    cd arena && ../energy-arena-participate/.venv/bin/python run.py                 all 5 point challenges
    ../energy-arena-participate/.venv/bin/python run.py load solar                  a subset (names or ids)
    ../energy-arena-participate/.venv/bin/python run.py price --date 2026-12-29     explicit target day
    ../energy-arena-participate/.venv/bin/python run.py load --submit               really send (deadline checked)

Uses the starter repo's own payload builder (correct anchoring/shape) + custom_model.py → dispatch.py.
"""
from __future__ import annotations
import argparse, json, sys, time
from datetime import date, datetime, timezone
from pathlib import Path

PIPELINE = Path(__file__).resolve().parent
REPO = PIPELINE.parent / "energy-arena-participate"
sys.path[:0] = [str(REPO), str(PIPELINE)]
import dispatch                                              # noqa: E402
from arenalib import log                                       # noqa: E402
from _challenge_catalog import get_active_challenge_lookup   # noqa: E402
from _starter_core import (DEFAULT_API_BASE, DEFAULT_TIMEZONE, _load_local_env_values, build_payload,  # noqa: E402
                           parse_target_start, save_payload_to_file, submit)
from zoneinfo import ZoneInfo                                # noqa: E402

PAYLOADS, LOGS = PIPELINE / "payloads", PIPELINE / "logs"


def resolve(names: list[str]) -> list[str]:
    by_name = {v[0]: k for k, v in dispatch.POINT.items()}
    by_name |= {"wind": None}
    ids = []
    for n in names or list(dispatch.POINT):
        if n == "wind": ids += ["6", "64"]
        elif n in dispatch.POINT: ids.append(n)
        elif n in by_name: ids.append(by_name[n])
        else: sys.exit(f"unknown target {n!r}; use {sorted(by_name)} or ids {list(dispatch.POINT)}")
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="*")
    ap.add_argument("--date", help="target day YYYY-MM-DD (default: next target start from the API)")
    ap.add_argument("--submit", action="store_true", help="really send to Energy Arena (default: dry run)")
    ap.add_argument("--no_refresh", action="store_true", help="use cached data (local re-runs)")
    a = ap.parse_args()
    dispatch.REFRESH["on"] = not a.no_refresh
    env = _load_local_env_values()
    arena_key, entsoe_key = env.get("ARENA_API_KEY", "").strip(), env.get("ENTSOE_API_KEY", "").strip()
    api = env.get("ARENA_API_BASE_URL", DEFAULT_API_BASE).strip() or DEFAULT_API_BASE
    open_ = get_active_challenge_lookup(api, arena_api_key=arena_key or None)

    summary = []
    for cid in resolve(a.targets):
        name, _, unit = dispatch.POINT[cid]; info = open_.get(cid, {}); t0 = time.time()
        if a.date:
            start = datetime.fromisoformat(f"{a.date}T00:00:00").replace(tzinfo=ZoneInfo(DEFAULT_TIMEZONE))
        else:
            start = parse_target_start(info["next_target_start"])
        D = start.date()
        log(f"challenge {cid} ({name}) → target {D}, deadline {info.get('next_submission_deadline', '?')}")
        try:
            p = build_payload(target_start=start, challenge_id=cid, area=None, entsoe_api_key=entsoe_key,
                              api_base=api, data_source="smard", arena_api_key=arena_key or None)
        except Exception as exc:
            log(f"  FAILED: {type(exc).__name__}: {exc}"); summary.append((cid, name, D, "failed", str(exc)[:60])); continue
        out = save_payload_to_file(p, str(PAYLOADS / D.isoformat() / f"c{cid}_{name}.json"))
        v = p["values"]
        log(f"  saved {out.relative_to(PIPELINE)}  mean {sum(v) / len(v):,.1f} {unit}  "
            f"min {min(v):,.1f}  max {max(v):,.1f}  ({time.time() - t0:.0f} s)")
        status = "dry run"
        if a.submit:
            dl = info.get("next_submission_deadline")
            if not dl or datetime.fromisoformat(dl) <= datetime.now(timezone.utc) or D != parse_target_start(
                    info["next_target_start"]).date():
                status = "NOT sent (deadline passed or not the open target)"
            else:
                status = "submitted" if submit(p, arena_key, api, dry_run=False) else "submit FAILED"
        summary.append((cid, name, D, status, ""))
        log(f"  {status}")

    LOGS.mkdir(exist_ok=True)
    with open(LOGS / "runs.jsonl", "a") as f:
        for cid, name, D, status, err in summary:
            f.write(json.dumps({"at": datetime.now().isoformat(timespec="seconds"), "challenge": cid,
                                "target": name, "day": D.isoformat(), "status": status, "error": err}) + "\n")
    print("\n" + "\n".join(f"  {cid:>3} {name:14s} {D}  {status} {err}" for cid, name, D, status, err in summary))


if __name__ == "__main__":
    main()
