# Solar 10a — physics engine + neural residual

```
ŷ_c = a0 · exp(s_θ(x_c)) · P_phys,c  +  cap_c · b_θ(x_c)        ŷ = Σ_c ŷ_c  (≥ 0)
```

- `P_phys,c`: deterministic pvlib output of 08 per cell. `a0`: physics-only gain fitted on each window's training days (≈ 0.66).
- `s_θ` multiplicative correction (log scale), `b_θ` additive correction per MW installed; both come from one MLP
  31 → 64 → 64 → 2 (same inputs as 09 hybrid). Last layer initialised to 0, so the model starts as "physics × a0".
- Everything else (protocol, early stopping, 1-seed weight-decay grid, 3 seeds) is identical to 09; the code
  reuses `09_pvnet/model.py` and only swaps the output layer.

| | val_long | Xmas/NY | spring | summer | autumn | test | test bias | train time |
|---|---|---|---|---|---|---|---|---|
| 09 hybrid | 1,663 | 976 | 1,905 | 1,964 | 1,621 | 962 | −236 | 593 s |
| **10a residual** | **1,592** | 1,067 | **1,798** | **1,765** | 1,629 | **933** | −280 | 242 s |

Lessons
- Starting from the physics answer helps most in the sunny blocks (summer −10 %, spring −6 %); in winter
  (Xmas) it is worse: there physics over-predicts ~2.8×, so a single a0 is a poor starting point.
- Faster training (2.5×): the net starts near a good solution and early stopping triggers sooner.
- The test level bias (forecast 0.9× actual) is not fixed — that is the job of plan step 2 (adaptivity).
