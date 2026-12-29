"""
08 / 09 — wind physics engine (windphys.py) alone and with a neural RESIDUAL (analogue of solar 10a).

    08 physics:   ŷ = a0 · Σ_c P_phys,c                       a0 = Σ P·y / Σ P² on the training days (one number)
    09 residual:  ŷ = Σ_c [ a0 · exp(s_θ(x_c)) · P_phys,c  +  cap_c · b_θ(x_c) ]

x_c,t (per cell = weather point, per quarter-hour): v100, v10, gust, hub-height equivalent wind v_e, shear α,
air density ρ, T, wind direction (u/v), P_phys,c/cap_c, turbine-class mix (16) + share of capacity with night-noise
and bat-protection shutdown obligations, hour of day, season, weekend/holiday, national forecast radiation
(sunny low-demand hours → negative prices → curtailment).
Variant 09_phys_resid_rl: + forecast load, solar and residual load (rload.py) as national inputs per quarter-hour.
Variant 09_phys_resid_rlown: the same with OUR load forecast (load model 16 base) instead of the TSO forecast.
f_θ: shared MLP k → 64 → 64 → 2 (SiLU), last layer initialised to 0 (start = physics × a0). PyTorch (MPS).
Walk-forward: one model per window on days ≤ window start − 2; early stopping on a random 15 % of those days;
weight decay from {1e-4, 1e-2} on the 4 validation blocks (1 seed), then 3 seeds averaged.
"""
import time
import numpy as np, torch
import common as C, windphys as W

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
SEEDS, MAX_EPOCHS, PATIENCE, BATCH_DAYS, LR = 3, 100, 8, 32, 5e-3
IP = 9                                                   # index of P_phys / cap in the per-cell input vector


def inputs(kind, rl=False):
    F = C.build(kind); D = W.build(kind); cu = D["cube"]; n, _, m = cu["P"].shape
    cap = D["cap_cell"].reindex(F["days"]).values.astype(np.float32)
    capq = np.maximum(cap, 1e-3)[:, None, :]
    sp = np.hypot(cu["u"], cu["v"]) + 1e-3
    w = [cu["v100"] / 10, cu["v10"] / 10, cu["gust"] / 10, cu["ve"] / 10, cu["alpha"], cu["rho"] / 1.225,
         cu["temp"] / 25, cu["u"] / sp, cu["v"] / sp, cu["P"] / capq]
    days = F["days"]; doy = days.dayofyear.values / 365.25 * 2 * np.pi; h = np.arange(96) / 96 * 2 * np.pi
    cal = F["cal"]; wk = np.maximum(cal.sat.values, np.maximum(cal.sun.values, cal.pub.values))
    g = np.stack([np.broadcast_to(np.sin(h), (n, 96)), np.broadcast_to(np.cos(h), (n, 96)),
                  np.broadcast_to(np.sin(doy)[:, None], (n, 96)), np.broadcast_to(np.cos(doy)[:, None], (n, 96)),
                  np.broadcast_to(wk[:, None], (n, 96)), F["ghi"].values / 1000], -1)            # (days, 96, 6)
    if rl:                                   # forecast residual load (rload.py): negative-price / curtailment risk
        import rload
        R = rload.build(days, source="own" if rl == "own" else "tso")
        g = np.concatenate([g, np.stack([R["load"].values / 6e4, R["solar"].values / 4e4, R["rl"].values / 4e4], -1)], -1)
    X = np.concatenate([np.stack(w, -1), np.broadcast_to(D["mix"][:, None], (n, 96, m, D["mix"].shape[-1])),
                        np.broadcast_to(g[:, :, None], (n, 96, m, g.shape[-1]))], -1)
    ok = np.isfinite(X).all((1, 2, 3)) & np.isfinite(cap).all(1)
    return F, np.nan_to_num(X).astype(np.float32), cap, ok


class ResNet(torch.nn.Module):
    def __init__(self, k, a0):
        super().__init__()
        self.f = torch.nn.Sequential(torch.nn.Linear(k, 64), torch.nn.SiLU(), torch.nn.Linear(64, 64), torch.nn.SiLU(),
                                     torch.nn.Linear(64, 2))
        torch.nn.init.zeros_(self.f[-1].weight); torch.nn.init.zeros_(self.f[-1].bias)
        self.a0 = a0

    def forward(self, x, cap):                                     # x (B, 96, cells, k), cap (B, cells) scaled
        h = self.f(x); s, b = h[..., 0].clamp(-3, 3), h[..., 1]; capb = cap[:, None, :]
        y = (self.a0 * torch.exp(s) * x[..., IP] * capb + capb * b).sum(-1)
        return y if self.training else torch.relu(y)


def gain(Xt, Ct, Yt, Mt, idx):
    ii = torch.as_tensor(idx, device=DEV); P = (Xt[ii, ..., IP] * Ct[ii][:, None, :]).sum(-1); M = Mt[ii]
    return float((P * Yt[ii] * M).sum() / (P * P * M).sum())


def train(Xt, Ct, Yt, Mt, idx, wd, seed):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    perm = rng.permutation(idx); nv = max(10, int(.15 * len(idx))); va, tr = perm[:nv], perm[nv:]
    net = ResNet(Xt.shape[-1], gain(Xt, Ct, Yt, Mt, tr)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=wd)
    def loss_on(ii):
        ii = torch.as_tensor(ii, device=DEV); e = (net(Xt[ii], Ct[ii]) - Yt[ii]) * Mt[ii]
        return (e ** 2).sum() / Mt[ii].sum()
    best, state, bad = np.inf, None, 0
    for ep in range(MAX_EPOCHS):
        net.train(); order = rng.permutation(tr)
        for b in range(0, len(order), BATCH_DAYS):
            opt.zero_grad(); l = loss_on(order[b:b + BATCH_DAYS]); l.backward(); opt.step()
        net.eval()
        with torch.no_grad(): v = float(loss_on(va))
        if v < best - 1e-7: best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE: break
    net.load_state_dict(state); return net, ep + 1


class Runner:
    def __init__(self, kind, rl=False):
        self.F, X, cap, self.ok = inputs(kind, rl)
        self.sc = 1e4 if kind == "onshore" else 1e3                 # MW → O(1) numbers
        Y = self.F["Y"].values / self.sc; M = np.isfinite(Y).astype(np.float32)
        self.Xt, self.Ct = torch.as_tensor(X, device=DEV), torch.as_tensor(cap / self.sc, device=DEV)
        self.Yt, self.Mt = torch.as_tensor(np.nan_to_num(Y).astype(np.float32), device=DEV), torch.as_tensor(M, device=DEV)
        self.cache, self.info = {}, {}
        print(f"{kind}: X {tuple(X.shape)} ({X.nbytes / 1e9:.2f} GB) on {DEV}", flush=True)

    def idx(self, s):
        return np.where(C.train_mask(self.F, C.set_days(s)[0], self.ok))[0]

    def physics(self, s):
        days = self.F["days"]; sd = C.set_days(s); ii = torch.as_tensor([days.get_loc(d) for d in sd], device=DEV)
        a0 = gain(self.Xt, self.Ct, self.Yt, self.Mt, self.idx(s))
        P = (self.Xt[ii, ..., IP] * self.Ct[ii][:, None, :]).sum(-1).cpu().numpy() * a0 * self.sc
        self.info.setdefault("a0", {})[s] = round(a0, 3)
        return dict(zip(sd, P))

    def residual(self, s, wd, seeds):
        days = self.F["days"]; sd = C.set_days(s); ii = torch.as_tensor([days.get_loc(d) for d in sd], device=DEV)
        t0 = time.time(); eps = []
        for seed in seeds:
            if (s, wd, seed) not in self.cache:
                net, ep = train(self.Xt, self.Ct, self.Yt, self.Mt, self.idx(s), wd, seed); eps.append(ep)
                with torch.no_grad(): self.cache[(s, wd, seed)] = net(self.Xt[ii], self.Ct[ii]).cpu().numpy()
        P = np.mean([self.cache[(s, wd, k)] for k in seeds], 0) * self.sc
        print(f"    {s} wd={wd:g} seeds {list(seeds)}: {len(self.idx(s))} train days, epochs {eps}, {time.time() - t0:.0f} s", flush=True)
        return dict(zip(sd, P))


def lookup(fc):
    flat = {d: v for s in fc.values() for d, v in s.items()}
    return lambda: (lambda D: flat[D])


def main(kind, out):
    rl = "own" if out.name.endswith("_rlown") else out.name.endswith("_rl")
    t0 = time.time(); R = Runner(kind, rl); F = R.F
    phys = {s: R.physics(s) for s in C.SETS}
    if not rl: C.final("08 physics engine × gain (MaStR turbines, hub-height wind, density, power curves)", lookup(phys), F,
            C.out_dir(kind, "08_physics"), n_jobs=1, extra={"a0": R.info["a0"]})
    grid = {}
    for wd in [1e-4, 1e-2]:
        fc = {s: R.residual(s, wd, [0]) for s in C.protocol.BLOCKS}
        grid[f"wd={wd:g}"] = C.scores(C.run_sets(lookup(fc), F, list(C.protocol.BLOCKS), n_jobs=1)[0])["val_long"]
        print(f"  wd={wd:g} (1 seed): val_long {grid[f'wd={wd:g}']:.0f}", flush=True)
    wd = min([1e-4, 1e-2], key=lambda w: grid[f"wd={w:g}"])
    fc = {s: R.residual(s, wd, range(SEEDS)) for s in C.SETS}
    C.final(f"09 physics + NN residual{(' + residual load (own load forecast)' if rl == 'own' else ' + residual load') if rl else ''} (a0·e^s·P_phys + cap·b, wd={wd:g})", lookup(fc), F, out, n_jobs=1,
            extra={"chosen": f"wd={wd:g}", "grid_1seed": grid, "a0": R.info["a0"],
                   "select_s": round(time.time() - t0, 1), "device": str(DEV)})
