"""
Benchmark: Chronos-3 inference on CPU vs Apple GPU (PyTorch "mps") for the exact inputs model 13 uses
(91-day context, cov = hdd_hol, horizon 192). Measures seconds/day after a warm-up and checks that the
GPU forecasts agree with the CPU ones (max / mean absolute difference of the 96 scored medians, in MW).

Usage:  python bench_gpu.py [N_DAYS]
"""
from __future__ import annotations
import sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))           # research/ (for shared/)
from shared import protocol, sequence as sq      # noqa: E402

warnings.filterwarnings("ignore")
CTX, KEYS = 91, ["hdd", "holiday"]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 64


def make_inputs(F, days, f32):
    y = sq.flat(F["Y"]); cov = sq.covariates(F); n = CTX * 96
    cast = (lambda a: np.asarray(a, dtype=np.float32)) if f32 else np.asarray
    out = []
    for d in days:
        end, hend = sq.cut(F["days"].get_loc(d))
        out.append({"target": cast(y[end - n: end]),
                    "past_covariates": {k: cast(cov[k][end - n: end]) for k in KEYS},
                    "future_covariates": {k: cast(cov[k][end: hend]) for k in KEYS}})
    return out


def predict(pipe, inputs, bs):
    _, mean = pipe.predict_quantiles(inputs, prediction_length=sq.H, quantile_levels=[0.5],
                                     cross_learning=False, batch_size=bs)
    return np.stack([m[0, -96:].float().cpu().numpy() for m in mean])


def patch_mps():
    """chronos3/text_layers.py:115 casts a step count to float64, which MPS lacks. Run that one small
    function on the CPU (exact, tiny tensors (B, L)) and move the result back."""
    from chronos.chronos3 import text_layers as tl
    orig = tl.context_scale_features
    tl.context_scale_features = lambda c, s: orig(c.cpu(), s.cpu()).to(c.device)


def sync(dev):
    if dev == "mps": torch.mps.synchronize()


if __name__ == "__main__":
    from chronos import Chronos3Pipeline
    patch_mps()
    F, _ = protocol.load_features()
    days = list(F["days"][-(N + 30):-30])               # N recent days with full context
    print(f"{N} days, torch {torch.__version__}, mps available: {torch.backends.mps.is_available()}\n", flush=True)
    rows, cpu_t = [], {}
    for model in ["chronos-3-tiny", "chronos-3-small"]:
        ref = None
        for dev, bs in [("cpu", 32), ("mps", 32), ("mps", 128)]:
            row = {"model": model, "device": dev, "batch": bs}
            try:
                pipe = Chronos3Pipeline.from_pretrained(f"amazon/{model}", device_map=dev)
                inp = make_inputs(F, days, f32=(dev == "mps"))
                predict(pipe, inp[:bs], bs); sync(dev)       # warm-up (kernel compilation, allocation)
                t0 = time.perf_counter(); P = predict(pipe, inp, bs); sync(dev); dt = (time.perf_counter() - t0) / N
                if dev == "cpu": ref, cpu_t[model] = P, dt
                row.update({"s/day": dt, "speedup": cpu_t[model] / dt,
                            "max|Δ| MW": np.abs(P - ref).max(), "mean|Δ| MW": np.abs(P - ref).mean()})
            except Exception as e:                           # MPS may lack an op / dtype
                row["error"] = f"{type(e).__name__}: {e}"[:160]
            rows.append(row); print(row, flush=True)
            pipe = None
    print("\n", pd.DataFrame(rows).round(4).to_string(index=False))
