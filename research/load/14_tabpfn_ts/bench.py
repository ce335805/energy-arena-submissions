"""
Timing test: TabPFN-TS run LOCALLY (Apple GPU via MPS if available) on our DE_LU load series.

For a few target days D, same protocol as 11/13: context = last C days up to end of D−2,
forecast 192 quarter-hours, score the last 96 (day D). Covariates: hdd + holiday (the 13 pick).
Accuracy on 4 days is only a sanity check; this script is about seconds per forecast.

Usage:  python bench.py [client [v4]] [ctx_days ...]     (default: local, 14 28 91)
        client = send to Prior Labs' API (TabPFN-4) instead of running on this laptop;
        v4 = ask the server for TabPFN-4 (library default is pinned to v3.5 in both modes).
Token: TABPFN_TOKEN in energy-arena-participate/.env (git-ignored).
"""
from __future__ import annotations
import os, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd

os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parents[3] / "energy-arena-participate" / ".env")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared import protocol, sequence as sq       # noqa: E402

warnings.filterwarnings("ignore")
KEYS = ["hdd", "holiday"]
MODE = "client" if "client" in sys.argv[1:] else "local"
CFG = {"model_path": "v4_default"} if "v4" in sys.argv[1:] else {}
CTXS = [int(a) for a in sys.argv[1:] if a.isdigit()] or [14, 28, 91]
DAYS = [pd.Timestamp(d) for d in ["2025-03-12", "2025-06-18", "2025-10-08", "2025-12-03"]]


def frames(F, y, cov, ts, d, ctx_days):
    i = F["days"].get_loc(d); end, hend = sq.cut(i); n = ctx_days * 96
    ctx = pd.DataFrame({"timestamp": ts[end - n: end], "target": y[end - n: end],
                        **{k: cov[k][end - n: end] for k in KEYS}})
    fut = pd.DataFrame({"timestamp": ts[end: hend], **{k: cov[k][end: hend] for k in KEYS}})
    return ctx, fut, y[hend - 96: hend]


if __name__ == "__main__":
    import torch
    from tabpfn_time_series import TabPFNTSPipeline, TabPFNMode
    print("mode", MODE, CFG or "v3.5 default", "| token set:", bool(os.environ.get("TABPFN_TOKEN")), "| mps available:", torch.backends.mps.is_available(), flush=True)

    F, _ = protocol.load_features()
    y = sq.flat(F["Y"]).astype(np.float32); ts = sq.timestamps(F)
    cov = {k: np.asarray(v, dtype=np.float32) for k, v in sq.covariates(F).items()}

    for c in CTXS:
        t0 = time.time()
        pipe = TabPFNTSPipeline(tabpfn_mode=TabPFNMode.CLIENT if MODE == "client" else TabPFNMode.LOCAL, max_context_length=c * 96,
                                tabpfn_model_config=CFG)
        t_init = time.time() - t0; secs, errs = [], []
        for d in DAYS:
            ctx, fut, truth = frames(F, y, cov, ts, d, c)
            t1 = time.time()
            p = pipe.predict_df(ctx, future_df=fut, quantiles=[0.5])
            secs.append(time.time() - t1)
            pred = p["target"].to_numpy()[-96:] if "target" in p else p.iloc[:, -1].to_numpy()[-96:]
            errs.append(np.sqrt(np.mean((pred - truth) ** 2)))
            print(f"  ctx {c:3d}d  {d.date()}  {secs[-1]:6.1f} s   RMSE {errs[-1]:6.0f} MW", flush=True)
        print(f"ctx {c}d ({c*96} rows): init {t_init:.1f} s, first {secs[0]:.1f} s, "
              f"rest mean {np.mean(secs[1:]):.1f} s/day, RMSE mean {np.mean(errs):.0f} MW\n", flush=True)
