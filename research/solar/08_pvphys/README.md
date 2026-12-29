# 08 — physics-informed solar: MaStR capacity × spatial weather × PV model

```
MaStR register (6.75 M units)          Open-Meteo day-ahead forecasts         pvlib
 kWp, inverter kW, date, postcode  ─┐   (GHI, DHI, T, wind) at 55 cells   ─┐   transposition (Hay-Davies)
 azimuth & tilt class, ground/roof  │                                      │   cell temperature (Faiman)
                                    ▼                                      ▼   p_dc = POA/1000·(1+γ(Tc−25))
             capacity per (cell, archetype, day) ──────────────►  P_phys(t) = Σ min(η·p_dc·DC, AC)
                                                                                   │
                                            statistical layer (gain / Kalman / ridge / GBDT) on top
```

| | idea | data |
|---|---|---|
| **A** capacity | daily installed capacity, only units *registered ≤ D−2* (what the register showed at the deadline) | MaStR bulk export (`../../shared/mastr.py`) |
| **B** geography | units → 1° cells (55 kept, small ones merged); one forecast point per cell at its capacity centroid | GeoNames postcode centroids for the 96 % of units without coordinates |
| **C** physics | plane-of-array irradiance per archetype (azimuth class × tilt class, ground vs roof), temperature loss, inverter clipping (DC/AC from MaStR) | pvlib |

Files: `pvphys.py` (A+B+C → `cache/phys.pkl`), `model.py` (variants), `diagnostics.py` (→ `diagnostics.png`).
Run: `python pvphys.py` (first time: MaStR parse 1.5 min + weather download ~30 min), then `python model.py [variant …]`.

## Results (RMSE MW; hyper-parameters on validation only)

| variant | val_long | test | compare with |
|---|---|---|---|
| physics_gain: g·P_phys, g from last 7 days | 1,853 | 1,216 | pure physics + 1 number |
| kalman: [P_ground, P_roof] ⊗ [1, sin h, cos h] + regional | 1,834 | 1,081 | 02 Kalman 1,865 / 1,303 |
| ridge (α=100) | **1,747** | 1,060 | 01 ridge 2,025 / 1,061 |
| gbdt (large) | **1,747** | 998 | 03 GBDT 2,068 / 986 |
| A_only_ridge: 01 with MaStR capacity only | 1,951 | 1,033 | |
| A_only_gbdt: 03 with MaStR capacity only | 2,016 | 993 | |
| ens_06: ½ (06 Chronos+MLP + 08 ridge) | **1,527** | 843 | 07 ensemble 1,581 / 909 |

The "08_pvphys" row in the solar results table (`../compare.py`) is the ridge variant: ridge and GBDT tie on validation
(1,747.2 vs 1,747.3), and ridge is 15× faster.

## Lessons

- **Most of the gain comes from B + C, less from A.** For ridge, the val RMSE goes 2,025 → 1,951 with A only
  (−4 %) → 1,747 with A+B+C (−14 % in total). For GBDT it goes 2,068 → 2,016 → 1,747 (−16 %).
- **The gains are seasonal.** Spring improves by 20 % (ridge 2,089 → 1,666) and summer by 15 % (2,445 → 2,086).
  The Nov/Dec test window and the Xmas block barely move: with low sun and small output, the remaining error is
  local fog, snow and the low-sun edges, which none of A/B/C fixes.
- **The physics is good in shape but not in level.** Raw P_phys correlates 0.986 with the actual quarter-hours,
  but it is 1.5× too high in summer and 2.8× too high around Christmas. The likely reason is that the "actual"
  is grid feed-in: rooftop self-consumption, plus curtailment and real-world losses (soiling, shading, snow,
  low-angle reflection), are not in the truth. The level is what the statistical layer learns. A single gain
  from the last 7 days already beats the old ridge, GBDT and MLP.
- **The physics adds information that Chronos does not have.** Averaging 06 with 08 ridge lowers val to 1,527,
  the best so far. Their errors are less correlated than those of 05 and 06.

## Caveats

- MaStR is a snapshot from today. Units that were registered and later deleted, or corrected afterwards,
  cannot be reconstructed, so there is a small amount of leakage in the capacity history.
- The ground/roof split cannot be identified cleanly from the data: both curves are nearly collinear, so
  per-season fitted gains swing between groups. Treat the self-consumption explanation as plausible, not proven.
- Feed-in limits (70 % / 60 % rule), snow cover, the horizon and the incidence-angle modifier are not modelled.
