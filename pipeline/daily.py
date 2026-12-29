"""Daily pipeline for target day D:  ingest → export (bridge) → predict → qa [→ report].

    python -m pipeline.daily [--date D] [--targets load solar …] [--steps ingest,predict,…] [--no-ingest]

Default D = tomorrow. Never submits: submission is `python -m pipeline.submit` (manual, with confirmation).
"""
from __future__ import annotations
import argparse
import os
import sys
import traceback
from datetime import date, timedelta
from typing import Callable

import numpy as np
import pandas as pd

from . import challenges, forecast_store
from .lake import catalog, paths
from .manifest import Run, StepResult
from .steps import qa

ORDER = ["20", "4", "6", "64", "2"]            # load first: wind and price read the own load forecast
STEPS = ["ingest", "export", "predict", "qa", "report"]


def resolve_targets(targets: list[str] | None) -> list[str]:
    if not targets:
        return list(ORDER)
    by_name = {c["target"]: cid for cid, c in challenges.all_challenges().items()}
    ids = {by_name.get(t, t) for t in targets}
    unknown = ids - set(ORDER)
    if unknown:
        raise KeyError(f"unknown target(s) {sorted(unknown)}")
    return [c for c in ORDER if c in ids]


def _default_forecasters() -> dict[str, Callable[[date], np.ndarray]]:
    from . import dispatch                                         # forecasters run as subprocesses
    os.environ["PIPELINE_NO_DOWNLOAD"] = "1"                       # the ingest step already fetched everything
    return {cid: (lambda D, f=f: f(D, True)) for cid, (_, f, _) in dispatch.POINT.items()}


def _data_stamp() -> dict[str, str]:
    import pyarrow.dataset as ds
    out = {}
    for table in catalog.TABLES:
        files = sorted((paths.silver() / table).glob("year=*/part.parquet"))
        if files:
            col = ds.dataset([str(f) for f in files[-1:]], format="parquet").to_table(columns=["known_at"]).column(0)
            out[table] = str(pd.Series(col.to_pandas()).max())
    return out


def _step(run: Run, name: str, fn) -> object:
    s = StepResult(name, started_at=pd.Timestamp.now(tz="UTC").isoformat())
    run.steps.append(s); run.save()
    try:
        res = fn(s)
        s.status = "ok"
        return res
    except Exception as exc:                                       # noqa: BLE001 (recorded, next step decides)
        s.status, s.detail["error"] = "failed", f"{type(exc).__name__}: {exc}"
        s.detail["traceback"] = traceback.format_exc(limit=5)
        return None
    finally:
        s.ended_at = pd.Timestamp.now(tz="UTC").isoformat(); run.save()


def main(D: date, targets: list[str] | None = None, steps: list[str] | None = None, *,
         ingest_fn=None, export_fn=None, forecasters=None, report_fn=None) -> Run:
    from .locking import lock
    with lock():                                                   # one writer of silver/gold at a time
        return _main(D, targets, steps, ingest_fn=ingest_fn, export_fn=export_fn, forecasters=forecasters,
                     report_fn=report_fn)


def _main(D, targets, steps, *, ingest_fn, export_fn, forecasters, report_fn) -> Run:
    cids = resolve_targets(targets)
    steps = steps or STEPS
    run = Run.new(D)
    run.challenges = {cid: {"status": "pending", "model_id": challenges.get(cid)["model"]} for cid in cids}
    from .infoset import infoset
    run.hindcast = bool(cids) and pd.Timestamp(run.started_at) > min(infoset(c, D).deadline for c in cids)
    if run.hindcast:
        print(f"note: {D} is past its deadline → hindcast run (stored, but not submittable and not a live score)")
    run.save()
    fallbacks: list[str] = []
    failed_inputs: list[str] = []

    if "ingest" in steps:
        def do_ingest(s):
            from .lake.ingest.run import ingest
            rep = (ingest_fn or ingest)()
            s.detail["datasets"] = {k: v.status for k, v in rep.per_dataset.items()}
            s.detail["failed"] = rep.failed
            fallbacks.extend(f"{k} → {v.used}" for k, v in rep.per_dataset.items() if v.status == "fallback")
            fallbacks.extend(f"{k} FAILED: {v.error}" for k, v in rep.per_dataset.items() if v.status == "failed")
            failed_inputs.extend(k for k, v in rep.per_dataset.items() if v.status == "failed")
        _step(run, "ingest", do_ingest)
        run.data_stamp = _data_stamp()

    if "export" in steps:
        def do_export(s):
            from .lake.export_legacy import export
            s.detail["files"] = len((export_fn or export)())
        _step(run, "export", do_export)

    values: dict[str, np.ndarray] = {}
    if "predict" in steps:
        fcs = forecasters or _default_forecasters()
        def do_predict(s):
            for cid in cids:
                t0 = pd.Timestamp.now(tz="UTC")
                try:
                    from .dispatch import to_local_slots
                    v = to_local_slots(fcs[cid](D), D)          # 96-slot model grid → 92/96/100 real slots
                    issued = pd.Timestamp.now(tz="UTC")
                    forecast_store.save_forecast(run.run_id, cid, run.challenges[cid]["model_id"], D, v, issued)
                    values[cid] = v
                    run.challenges[cid].update(status="predicted", seconds=round((issued - t0).total_seconds(), 1),
                                               mean=round(float(np.nanmean(v)), 2))
                except Exception as exc:                           # noqa: BLE001
                    run.challenges[cid].update(status="failed", error=f"{type(exc).__name__}: {str(exc)[:300]}")
                run.save()
        _step(run, "predict", do_predict)

    if "qa" in steps:
        def do_qa(s):
            prev = {}
            for cid in values:
                try:
                    prev[cid] = forecast_store.load_forecast(D - timedelta(days=1), cid).to_numpy()
                except LookupError:
                    pass
            failed_steps = [x.name for x in run.steps if x.status == "failed" and x.name in ("ingest", "export")]
            found = qa.check(D, values, fallbacks=fallbacks, previous=prev, failed_inputs=failed_inputs,
                             failed_steps=failed_steps)
            run.findings = [f.to_dict() for f in found]
            bad = qa.blocked(found)
            for cid in values:
                run.challenges[cid]["status"] = "blocked" if cid in bad else "passed"
        _step(run, "qa", do_qa)

    if "report" in steps:
        def do_report(s):
            if report_fn is None:
                from .report import daily as report_fn_default
            s.detail["path"] = str((report_fn or report_fn_default)(D, run))
        _step(run, "report", do_report)

    st = {c["status"] for c in run.challenges.values()}
    run.status = "failed" if st & {"failed", "pending", "predicted"} else "blocked" if "blocked" in st else "passed"
    run.save()
    return run


def cli(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", type=date.fromisoformat, default=date.today() + timedelta(days=1))
    ap.add_argument("--targets", nargs="*")
    ap.add_argument("--steps", type=lambda s: s.split(","))
    ap.add_argument("--no-ingest", action="store_true", help="skip download (use what is in the lake)")
    a = ap.parse_args(argv)
    steps = a.steps or [s for s in STEPS if not (a.no_ingest and s == "ingest")]
    run = main(a.date, a.targets, steps)
    print(f"\nrun {run.run_id}  status {run.status}  manifest {run.path()}")
    for cid, c in run.challenges.items():
        print(f"  {cid:>3} {challenges.get(cid)['target']:14s} {c['status']:8s} {c.get('mean', '')} {c.get('error', '')}")
    for f in run.findings:
        print(f"  [{f['level']}] {f['challenge_id']} {f['rule']}: {f['detail']}")
    return 0 if run.status == "passed" else 1


if __name__ == "__main__":
    sys.exit(cli(sys.argv[1:]))
