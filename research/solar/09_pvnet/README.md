# 09 — physics-structured neural network (one shared net for all 55 cells)

> **Chosen direction for solar (2026-12-26): the hybrid variant.** Roadmap: [`docs/06_solar_focus.md`](../../../docs/06_solar_focus.md).

```
for every cell c, quarter-hour t:   x_{c,t} = [cell weather, sun geometry, MaStR archetype mix, season, weekend, snow]
                                               (+ per-cell P_phys / cap from 08 in the hybrid)
                                    g_θ(x_{c,t}) = "power per MW installed"   (MLP 64-64, softplus ≥ 0, shared)
national forecast:                  ŷ(t) = Σ_c cap_c(D) · g_θ(x_{c,t})        cap_c from MaStR (known at D)
loss:                               only the national total is observed  → Σ_t (ŷ(t) − y(t))²
```

Same inputs as the 08 physics layer, but the conversion (transposition, temperature, losses, self-consumption,
clipping, low-sun behaviour) is **learned** instead of fixed textbook formulas. Weight sharing across cells
makes it trainable from about 1,000 days: each day gives 55 cells × ~50 daytime slots for the same function.

Training (PyTorch, MPS): one model per evaluation window, on days ≤ window start − 2 (stricter than D−2);
early stopping on a random 15 % of those days; AdamW lr 5e-3, batches of 32 days, about 30 s per training.
Weight decay was chosen on validation with 1 seed; the chosen value was then run with 3 seeds averaged.

## Results (RMSE MW)

| variant | val_long | Xmas/NY | spring | summer | autumn | test | test energy fc/actual |
|---|---|---|---|---|---|---|---|
| pure (no physics inputs) | 1,708 | 1,018 | 1,954 | 2,003 | 1,672 | 1,095 | 0.90 |
| hybrid (+ P_phys per cell) | 1,663 | **976** | 1,905 | 1,964 | 1,621 | 962 | 0.91 |
| 08 physics + ridge (for reference) | 1,747 | 1,363 | 1,666 | 2,086 | 1,797 | 1,060 | 1.05 |
| **ens_3: ⅓ (06 + 08 ridge + 09 hybrid)** | **1,509** | 1,089 | 1,467 | 1,778 | 1,616 | **797** | |
| TSO reference | 1,187 | 771 | 1,066 | 1,621 | 1,130 | 804 | |

## Lessons

- **The learned conversion beats the fixed physics in winter, the fixed physics wins in spring.** At Xmas/NY the
  net makes 28 % less error (976 vs 1,363): it learned the low-sun edges and the real winter level, where the
  textbook model is worst. In spring the fixed physics with ridge is better (1,666 vs 1,905).
- **The physics inputs still help the net:** hybrid beats pure by 3 % on val and 12 % on test. The net learns faster
  when the transposition is already done for it, the usual result for grey-box models.
- **Different error structure, so the ensemble is valuable.** Chronos (history and level), physics + ridge
  (stable physics) and the structured net (learned conversion) are wrong in different situations. Their
  average is the best solar forecast so far: val 1,509, and on test 797, level with the TSO (804).
  Caveat: this combination was picked after looking at several ensembles. The selection used val only, but
  test numbers were visible, and the test window has only 28 days.
- **Seed noise is large.** With 1 seed, val came out at 1,600 (hybrid) and 1,668 (pure). The 3-seed average is
  worse (1,663 / 1,708), so seed 0 was lucky. Only the 3-seed numbers are reported.
- **The net under-forecasts the test window by 9 % of energy.** Like the static models, it has no adaptivity.
  A recent-level gain (as in 08 physics_gain or Kalman) on top is the obvious next fix.

Run: `python model.py` (pure + hybrid, ~10 min each, in parallel on MPS), then `python model.py ens`.
Known inefficiency: the night-slot filter does not trigger (2 days with missing clear-sky values make every slot
"day"), so night quarter-hours are computed and then masked. Removing them would cut the time by about 30 %.
