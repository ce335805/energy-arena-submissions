"""
Solar 09 — physics-STRUCTURED neural network: one small net g_θ shared by all 55 weather cells.

    ŷ(D, t) = Σ_c  cap_c(D) · g_θ( x_{c,t} )          cap_c(D) = MaStR AC capacity of cell c known at D (as 08)
    loss    = Σ_{D, daytime t} ( ŷ(D,t) − y(D,t) )²     only the national total is observed

    x_{c,t} = [GHI, DHI, clear-sky GHI, clear-sky index, T, wind, sin(elev), sin/cos(sun azimuth)   ← cell weather / geometry
               archetype mix of cell c (top-15 azimuth/tilt/ground-roof classes + other)        ← from MaStR, per day
               sin/cos day-of-year, weekend/holiday, forecast snow (national)]                  ← context
    hybrid:  + P_phys,c / cap_c and P_noclip,c / cap_c (the pvlib output of 08 for that cell)

g_θ: MLP (n_in → 64 → 64 → 1, SiLU, softplus output ≥ 0), trained in PyTorch (MPS). Learns transposition,
temperature, losses, self-consumption, clipping … from the data, instead of the fixed formulas of 08.

Walk-forward: one model per evaluation window, trained on days ≤ (window start − 2), i.e. stricter than D−2.
Early stopping on a random 15 % of those days (so the most recent weeks stay in training).
Variants: pure (no P_phys inputs) and hybrid; weight decay chosen on the 4 validation blocks with 1 seed,
the chosen setting is then run with 3 seeds (averaged) on validation and test. Night slots are never computed.
"""
import json, pickle, sys, time
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "08_pvphys"))
import numpy as np, pandas as pd, torch
import common as C
import pvphys

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
SEEDS, MAX_EPOCHS, PATIENCE, BATCH_DAYS, LR = 3, 100, 8, 32, 5e-3


def inputs(hybrid: bool):
    F = C.build(); pvphys.build(); D = pickle.loads((pvphys.CACHE / f"cells{C.wf.wx_suffix()}.pkl").read_bytes())
    days = F["days"]; cube = D["cube"]; n, _, m = cube["ghi"].shape
    cap = D["cap_cell"].reindex(days).values.astype(np.float32)                          # MW, (days, cells)
    capq = np.maximum(cap, 1.0)[:, None, :]
    cs = cube["cs"]
    w = [cube["ghi"] / 1000, cube["dhi"] / 1000, cs / 1000, np.clip(cube["ghi"] / np.maximum(cs, 20), 0, 1.3) * (cs > 20),
         cube["temp"] / 25, cube["wind"] / 10, cube["sin_el"], cube["sin_az"], cube["cos_az"]]
    if hybrid:
        w += [cube["P"] / capq, cube["P_noclip"] / capq]
    doy = days.dayofyear.values / 365.25 * 2 * np.pi
    cal = F["cal"]; wk = np.maximum(cal.sat.values, np.maximum(cal.sun.values, cal.pub.values))
    glob = np.stack([np.sin(doy), np.cos(doy), wk, F["snow3"].values / 5], -1).astype(np.float32)   # (days, 4)
    day = ~C.night(F)
    slots = np.where(day[np.isfinite(cs.sum((1, 2)))].any(0))[0]                        # daytime slots (66 of 96)
    X = np.concatenate([np.stack([a[:, slots] for a in w], -1),                         # (days, S, cells, k)
                        np.broadcast_to(D["mix"][:, None], (n, len(slots), m, D["mix"].shape[-1])),
                        np.broadcast_to(glob[:, None, None], (n, len(slots), m, glob.shape[-1]))], -1)
    ok = np.isfinite(X).all((1, 2, 3)) & np.isfinite(cap).all(1)
    X = np.nan_to_num(X).astype(np.float32)
    return F, X, cap / 1e4, slots, day, ok


class Net(torch.nn.Module):
    def __init__(self, k):
        super().__init__()
        self.f = torch.nn.Sequential(torch.nn.Linear(k, 64), torch.nn.SiLU(), torch.nn.Linear(64, 64), torch.nn.SiLU(),
                                     torch.nn.Linear(64, 1))

    def forward(self, x, cap):                                   # x (B, S, cells, k), cap (B, cells) → (B, S)
        g = torch.nn.functional.softplus(self.f(x).squeeze(-1))  # power per unit capacity, ≥ 0
        return (g * cap[:, None, :]).sum(-1)


def train(Xt, Ct, Yt, Mt, idx, wd, seed):
    """Fit one net on day indices idx (random 15 % held out for early stopping). Returns the best state."""
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    perm = rng.permutation(idx); nv = max(10, int(.15 * len(idx))); va, tr = perm[:nv], perm[nv:]
    net = Net(Xt.shape[-1]).to(DEV); opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=wd)
    def loss_on(ii):
        ii = torch.as_tensor(ii, device=DEV); e = (net(Xt[ii], Ct[ii]) - Yt[ii]) * Mt[ii]
        return (e ** 2).sum() / Mt[ii].sum()
    best, best_state, bad = np.inf, None, 0
    for ep in range(MAX_EPOCHS):
        net.train(); order = rng.permutation(tr)
        for b in range(0, len(order), BATCH_DAYS):                     # one shuffled pass over the training days
            opt.zero_grad(); l = loss_on(order[b:b + BATCH_DAYS]); l.backward(); opt.step()
        net.eval()
        with torch.no_grad(): v = float(loss_on(va))
        if v < best - 1e-6: best, bad, best_state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE: break
    net.load_state_dict(best_state); return net, ep + 1


CACHE_P = {}                                                                             # (variant, set, wd, seed) → preds


def forecasts(F, X, cap, slots, day, ok, wd, sets, seeds, tag):
    """{set: {day: 96-vector}}: mean of nets (one per seed) per window, trained on days ≤ window start − 2."""
    days = F["days"]; Y = F["Y"].values / 1e4
    Yd = np.nan_to_num(Y[:, slots]).astype(np.float32); M = (day[:, slots] & np.isfinite(Y[:, slots])).astype(np.float32)
    Xt, Ct = torch.as_tensor(X, device=DEV), torch.as_tensor(np.nan_to_num(cap), device=DEV)
    Yt, Mt = torch.as_tensor(Yd, device=DEV), torch.as_tensor(M, device=DEV)
    out, info = {}, {}
    for s in sets:
        sd = C.set_days(s); idx = np.where(C.train_mask(F, sd[0], ok))[0]
        ii = torch.as_tensor([days.get_loc(d) for d in sd], device=DEV); eps = []; t0 = time.time()
        for seed in seeds:
            key = (tag, s, wd, seed)
            if key not in CACHE_P:
                net, ep = train(Xt, Ct, Yt, Mt, idx, wd, seed); eps.append(ep)
                with torch.no_grad(): CACHE_P[key] = net(Xt[ii], Ct[ii]).cpu().numpy()
        P = np.mean([CACHE_P[(tag, s, wd, sd_)] for sd_ in seeds], 0) * 1e4
        out[s] = {}
        for d, p in zip(sd, P):
            full = np.zeros(96); full[slots] = p; out[s][d] = np.where(day[days.get_loc(d)], full, 0.0)
        info[s] = {"train_days": int(len(idx)), "new_epochs": eps, "s": round(time.time() - t0, 1)}
        print(f"    {s} wd={wd:g} seeds {seeds}: {len(idx)} train days, epochs {eps}, {time.time() - t0:.0f} s", flush=True)
    return out, info


def lookup(fc):
    flat = {d: v for s in fc.values() for d, v in s.items()}
    return lambda: (lambda D: flat[D])


def ensemble():
    """⅓ (06 Chronos+MLP + 08 physics+ridge + 09 hybrid): best val_long among the ensembles we tried."""
    F = C.build(); S = HERE.parent
    members = ["06_chronos_mlp", "08_pvphys/ridge", "09_pvnet/hybrid"]
    fcs = [{pd.Timestamp(d): g.sort_values("slot").forecast.values for d, g in pd.read_csv(S / m / "forecasts.csv").groupby("day")}
           for m in members]
    C.final("09 ensemble: ⅓ (06 + 08 ridge + 09 hybrid)", lambda: (lambda D: sum(f[D] for f in fcs) / 3), F,
            HERE / "ens_3", n_jobs=1, extra={"members": members})


if __name__ == "__main__":
    variants = sys.argv[1:] or ["pure", "hybrid"]
    if variants == ["ens"]: ensemble(); sys.exit()
    for v in variants:
        t0 = time.time(); F, X, cap, slots, day, ok = inputs(hybrid=(v == "hybrid"))
        print(f"{v}: X {X.shape} ({X.nbytes / 1e9:.2f} GB) on {DEV}", flush=True)
        grid = {}
        for wd in [1e-4, 1e-2]:                                       # grid search: 1 seed per configuration
            fc, _ = forecasts(F, X, cap, slots, day, ok, wd, list(C.protocol.BLOCKS), [0], v)
            grid[f"wd={wd:g}"] = C.scores(C.run_sets(lookup(fc), F, list(C.protocol.BLOCKS), n_jobs=1)[0])["val_long"]
            print(f"  {v} wd={wd:g} (1 seed): val_long {grid[f'wd={wd:g}']:.0f}", flush=True)
        wd = min([1e-4, 1e-2], key=lambda w: grid[f"wd={w:g}"])
        fc, info = forecasts(F, X, cap, slots, day, ok, wd, list(C.SETS), list(range(SEEDS)), v)   # chosen: 3 seeds
        title = "pure (no physics inputs)" if v == "pure" else "hybrid (+ per-cell P_phys inputs)"
        C.final(f"09 structured NN, {title} (wd={wd:g})", lookup(fc), F, HERE / v, n_jobs=1,
                extra={"chosen": f"wd={wd:g}", "grid_1seed": grid, "select_s": round(time.time() - t0, 1),
                       "train_info": info,
                       "device": str(DEV)})
