"""
Solar 10a — physics engine + neural RESIDUAL (grey-box). Same inputs, training loop and protocol as 09 hybrid;
only the output layer changes:

    09 hybrid:  ŷ_c = cap_c · softplus(f_θ(x_c))                     net produces the whole power
    10a:        ŷ_c = a0 · exp(s_θ(x_c)) · P_phys,c  +  cap_c · b_θ(x_c)
                ŷ   = Σ_c ŷ_c   (clamped ≥ 0 at prediction time)

    P_phys,c  deterministic pvlib output of 08 for cell c (MW)
    a0        global gain Σ P·y / Σ P² fitted on the window's training days (≈ 0.65), fixed, not learned
    s_θ       multiplicative correction (log scale, clipped to ±3) — self-consumption, snow, soiling, bias
    b_θ       additive correction per unit capacity — what physics cannot know (low sun, wrong GHI, curtailment)

The last layer is initialised to zero, so before training ŷ = a0 · P_phys exactly ("physics × gain"); the net only
learns the deviation from the physics. f_θ: MLP 31 → 64 → 64 → 2 (SiLU).
"""
import importlib.util, sys, time
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "08_pvphys"))
import numpy as np, torch
import common as C

spec = importlib.util.spec_from_file_location("pvnet09", HERE.parent / "09_pvnet" / "model.py")
N9 = importlib.util.module_from_spec(spec); spec.loader.exec_module(N9)
IP = 9                                       # feature index of P_phys / cap in the 09 hybrid input vector
STATE = {"a0": 1.0}


class ResNet(torch.nn.Module):
    def __init__(self, k):
        super().__init__()
        self.f = torch.nn.Sequential(torch.nn.Linear(k, 64), torch.nn.SiLU(), torch.nn.Linear(64, 64), torch.nn.SiLU(),
                                     torch.nn.Linear(64, 2))
        torch.nn.init.zeros_(self.f[-1].weight); torch.nn.init.zeros_(self.f[-1].bias)   # start = physics × a0
        self.a0 = STATE["a0"]

    def forward(self, x, cap):                                    # x (B, S, cells, k), cap (B, cells) in 1e4 MW
        h = self.f(x); s, b = h[..., 0].clamp(-3, 3), h[..., 1]
        capb = cap[:, None, :]
        P = x[..., IP] * capb                                     # physics power of each cell, 1e4 MW
        y = (self.a0 * torch.exp(s) * P + capb * b).sum(-1)
        return y if self.training else torch.relu(y)


_train09 = N9.train


def train(Xt, Ct, Yt, Mt, idx, wd, seed):
    """Fit a0 on the training days (physics-only least squares), then train the residual net as in 09."""
    ii = torch.as_tensor(idx, device=Xt.device)
    P = (Xt[ii, ..., IP] * Ct[ii][:, None, :]).sum(-1); M = Mt[ii]
    STATE["a0"] = float((P * Yt[ii] * M).sum() / (P * P * M).sum())
    return _train09(Xt, Ct, Yt, Mt, idx, wd, seed)


N9.Net, N9.train = ResNet, train                                   # forecasts() in 09 now builds/trains ResNet


if __name__ == "__main__":
    t0 = time.time(); F, X, cap, slots, day, ok = N9.inputs(hybrid=True)
    print(f"10a residual: X {X.shape} on {N9.DEV}", flush=True)
    grid = {}
    for wd in [1e-4, 1e-2]:
        fc, _ = N9.forecasts(F, X, cap, slots, day, ok, wd, list(C.protocol.BLOCKS), [0], "res")
        grid[f"wd={wd:g}"] = C.scores(C.run_sets(N9.lookup(fc), F, list(C.protocol.BLOCKS), n_jobs=1)[0])["val_long"]
        print(f"  wd={wd:g} (1 seed): val_long {grid[f'wd={wd:g}']:.0f}  (a0 last window {STATE['a0']:.3f})", flush=True)
    wd = min([1e-4, 1e-2], key=lambda w: grid[f"wd={w:g}"])
    fc, info = N9.forecasts(F, X, cap, slots, day, ok, wd, list(C.SETS), list(range(N9.SEEDS)), "res")
    C.final(f"10a physics + NN residual (a0·e^s·P_phys + cap·b, wd={wd:g})", N9.lookup(fc), F, HERE / "residual",
            n_jobs=1, extra={"chosen": f"wd={wd:g}", "grid_1seed": grid, "select_s": round(time.time() - t0, 1),
                             "train_info": info, "device": str(N9.DEV)})
