# T28 report: how to gain +0.01 to +0.02 (Fable 5.2 investigation, 2026-11-28)

## Summary

- **Found and measured a +0.010 / +0.013 lever (V1 / VM) that needs no GPU**: replace the single ridge member (FBn3) with an equal-weight "zoo" of 8 cheap per-pixel ridges, 6 of which fit separate slopes per hour of day, and raise the linear weight from 0.20 to 0.40.
- Reference (C13h analog: 0.80 ens + 0.20 FBn3 + 00 UTC model): V1 0.48312, VM 0.42916. New blend (0.60 ens + 0.40 zoo8 + 00 UTC model): **V1 0.4931, VM 0.4418**.
- Expected public LB: about C13h + 0.008, so roughly 0.510. This uses the C11b transfer ratio (V1 +0.0039 gave LB +0.0033).
- **I found nothing that supports 0.52 with official data only.** The remaining error is a hidden large-scale state that the 4 surface GFS fields do not determine. Everything else I measured adds +0.000 to +0.004.
- Scratch code and arrays are in `/tmp/fable/` (RAM-backed, lost on reboot). Nothing in the repository was touched.

## 1. Ranked plan

All gains are against the C13h analog above, at pre-registered fixed weights, with the 00 UTC model applied after the blend (alpha 0.56, 0.97, 0.97, 0.96). "p05" is the 5th percentile of a paired 10-day bootstrap.

| # | Lever | V1 | VM | Cost | Risk |
|---|---|---|---|---|---|
| 1 | 0.60 ens + 0.40 zoo8 + 00 UTC model | **+0.0099** (p05 +0.0044) | **+0.0126** (p05 +0.0060) | CPU, about 10 min for the full fit | Low |
| 2 | Same with LGBr: 0.55 ens + 0.35 zoo8 + 0.10 LGBr | +0.0098 (p05 +0.0041) | +0.0141 (p05 +0.0067) | None, LGBr_full exists | Low; helps May only |
| 3 | Second-stage ridge on whole-day GFS context (PCs of the day's GFS at 00, 03, …, 21 UTC), per target hour, added at 0.4 strength | +0.0010 to +0.0020 | +0.0009 to +0.0020 | CPU, minutes | Medium: measured on top of the old blend, not the new one |
| 4 | Out-of-fold U-Net predictions (5 date blocks × 3 members), then an hour-local ridge or LightGBM on the U-Net residual | not measured | not measured | About 2 GPU-h on a T4 | Medium; my guess is +0.002 to +0.005 |
| 5 | Ask the organizers whether extra Open-Meteo GFS variables for the same dates (pressure-level wind, soil moisture, cloud) count as official data | not measured | not measured | One message | Rule 7c forbids it today |

### Evidence for lever 1

- **Each hour-local ridge is no better alone than FBn3, but far more useful in the blend.** Alone: 0.37–0.42 (V1) versus FBn3 0.406. As a third member (0.70 ens + 0.15 FBn3 + 0.15 new): +0.005 to +0.006 on V1 and +0.006 to +0.008 on VM, for every variant tried.
- **Averaging them makes a strong second family.** zoo8 alone scores 0.4359 (V1) / 0.4050 (VM).
- **The gain is positive in every 5-day block of both folds**: +0.006 to +0.015 in June, +0.009 to +0.017 in May.
- **All four variables improve on V1** (RMSE −1.5% to −3.2%). On VM, RH and T improve by 4.5–5.3%, V by 1.1%, and U is flat.
- **The U-Net weight is on a plateau.** With zoo8, V1 gains are +0.0080 / +0.0099 / +0.0103 / +0.0103 at ens weight 0.70 / 0.60 / 0.55 / 0.50. I chose 0.60 as the conservative end.
- **CPU members alone match the U-Net ensemble.** 0.60 zoo8 + 0.40 LGBr with no U-Net at all: V1 0.4756 (the 15-U-Net ensemble alone is 0.4742), VM 0.4462.
- **The linear family saturates here.** Three regime-local ridges and three variants with quadratic and gradient interaction features added nothing to zoo8 (alone 0.434–0.435 V1, blend gain unchanged).

### What I measured and ruled out

- **Whole-run GFS context (direction 1).** Per-target-hour ridge on day-level PCs over the out-of-fold FBn3 residual improves the ridge alone by +0.008 to +0.011 but the blend by only +0.001 to +0.002. The U-Nets already carry most of it. A ConvGRU over the run has no supporting evidence: the error saturates within 3 hours of the init (see section 3).
- **Leaderboard probing for a July bias.** Simulated by treating 10 random fold days as public: 28 probes (hour × variable domain means) return +0.0014 (V1) / +0.0042 (VM) on the other days, with a negative p05 on V1. Not worth 28 slots, and not reproducible from official data.
- **May bias applied to June.** The hour × pixel bias fields of the two folds correlate 0.02–0.15. Subtracting 25% of the May field from June costs −0.0043. The Log was right.
- **Sample submission leak.** It equals the training hour-of-day climatology (mean absolute difference 0.0025, which is rounding). No leak.

### Where the remaining error lives (direction 2)

Normalised RMSE of the C13h analog on V1 (VM is similar, slightly worse):

| UTC hour | RH | T | U | V |
|---|---|---|---|---|
| 00 | 0.21 | 0.10 | 0.06 | 0.07 |
| 01 | 0.26 | 0.33 | 0.45 | 0.44 |
| 03 | 0.33 | 0.41 | 0.62 | 0.66 |
| 09 | 0.43 | 0.53 | 0.66 | 0.77 |
| 15 | 0.32 | 0.39 | 0.58 | 0.71 |
| 21 | 0.35 | 0.43 | 0.67 | 0.88 |

- 00 UTC is finished: it holds 0.1–4% of each variable's squared error.
- 21 UTC V is the worst cell (19–23% of V's squared error).

Oracle upper bounds (score gain if that error component were removed):

| Component removed | V1 | VM |
|---|---|---|
| Per-frame 30 × 21 km block means (35 numbers per frame) | +0.113 | +0.130 |
| Per-day, per-pixel mean | +0.093 | +0.124 |
| Fold hour × pixel bias | +0.036 | +0.099 |
| Per-frame domain mean | +0.022 | +0.017 |
| Fold hour × variable bias (32 numbers) | +0.0035 | +0.0056 |

- **The error is large-scale.** 30 km block means hold 30–59% of the squared error; 15 km blocks hold 51–72%.
- **It persists.** Within-day error correlation at 3 h lag is 0.35–0.60; day-mean error fields correlate 0.30–0.46 (V1) and 0.50–0.72 (VM) from one day to the next.
- **It drifts with the season in May.** VM score by 5-day block: 0.520, 0.485, 0.413, 0.426, 0.376, 0.375. June shows no such trend.
- My reading: a slowly varying state that WRF sees and we do not (GFS upper-air wind and humidity, soil moisture) drives most of it. That is why more context from the same 4 surface fields adds so little.

## 2. First experiment: the hour-local ridge zoo (candidate C15)

A working reference is `/tmp/fable/gr_full.py` (function `member`, dict `ZOO`). It reproduces the validation members to float16 rounding. Copy it into the repo as `train/exp/t28/zoo.py` before `/tmp` is cleared.

**Inputs.** Raw GFS `X` (n, 17, 13, 4), train and test concatenated; lags from `common.lag_index`, computed per period as in `fam_b.py`.

**Grouping.** Each WRF pixel is assigned its nearest GFS cell (same `gi`, `gj` as `fam_b.py`). Pixels sharing a cell form a group (about 40 groups) and share one design matrix, which is what makes this fast.

**Features per group.** The 4 GFS variables on the 3×3 cells around the group's cell (edge-clipped), at each lag. 180 features for lags −2..2. No interpolated-GFS features. Global-slope members also get 3 hour harmonics.

**Target.** `Y − gfs_to_wrf(X)` at lag 0, all 4 variables, all pixels of the group at once.

**Fit.** For each scored hour h (0, 3, …, 21) a weighted ridge over all training hours:
- sample weight = `exp(−0.5 (dh/sig)²)` × `exp(−(age in days)/tau)`, where dh is the circular hour distance to h; rows below 1e-4 of the maximum weight are dropped;
- features standardised with the weighted mean and standard deviation; weighted, unpenalised intercept;
- penalty `lam × sum(weights) × I`.

**Members** (default lags −2..2, 3×3, no recency):

| Name | sig (h) | lam | Change from default |
|---|---|---|---|
| HLa | 1.0 | 0.10 | |
| HLb | 2.0 | 0.03 | |
| HLc5 | 2.0 | 0.10 | 5×5 cells |
| HLd_tau30 | 2.0 | 0.10 | recency tau 30 days |
| HLg_lag6 | 2.0 | 0.10 | lags −6, −3, −1, 0, 1, 3, 6 |
| HLf_lag0 | 2.0 | 0.03 | lag 0 only |
| GLtau30 | global slopes | 0.03 | recency tau 30 days, hour harmonics |
| FBn3 | existing file | | |

**zoo8** = equal mean of the 8, RH clipped to [0, 100]. Members only predict scored hours; the other hours are filled with interpolated GFS and must not be used.

**Blend.** `0.60 × ens + 0.40 × zoo8`, then the 00 UTC model with the T25 alphas, then clip RH. For the test: ens20, `zoo8_full` fitted on all 2,935 training hours, `h00_full`.

**Validation.** `fitter.fold_stats` and `evaluate` on V1 and VM with fixed coefficients, against the C13h analog; `day_bootstrap` with k = 10. Use `AnEnR_vmfwd_val.npy` for anything involving AnEnR on VM (see section 3).

**Pass bar.** At least +0.006 on both folds with p05 above +0.003. Expected: +0.0099 / +0.0126.

**Cross-check for the test build.** `/tmp/fable/zoo8_full_test.npy` (scored hours only). Mean |zoo8 − FBn3_full| at scored hours: RH 2.68, T 0.30, U 0.42, V 0.38.

**Submissions (3 slots).**
1. C15a = 0.60 ens + 0.40 zoo8 + 00 UTC model.
2. C15b = 0.70 ens + 0.30 zoo8 + 00 UTC model. This brackets the weight: the public LB preferred a lower FBn3 weight (vertex 0.17) than VM did.
3. C15c = 0.55 ens + 0.35 zoo8 + 0.10 LGBr + 00 UTC model.

**Final pair (direction 5).** Slot 1: the better of C15a and C15b on the public LB, provided it is within noise of its validation rank. Slot 2: C15c, which is better on VM and carries a third family. Keep C13h only as a fallback if the zoo fails on the public LB. T26 must store the zoo coefficients or refit them in the notebook; the fit is deterministic and takes minutes on CPU.

## 3. Earlier conclusions that do not hold

- **L49, L50, E6 (L54): "the ridge family and its weight axis are exhausted."** Wrong. The family was limited by one set of slopes for all 24 hours. Hour-local slopes plus member averaging are worth +0.010 / +0.013, and the optimal linear weight moves to 0.40–0.50. The "vertex at w ≈ 0.17" holds only for FBn3 without the 00 UTC model.
- **L28, L35: "no lever of this size exists; odds of +0.01 below 30%."** A +0.010 lever existed on CPU.
- **L17, L18: "error grows with lead time; it is chaotic divergence."** The error saturates by 03 UTC (U: 0.06 at 00, 0.45 at 01, 0.62 at 03, 0.66 at 09) and then follows the diurnal cycle. It is large-scale and persistent, not small-scale chaos. It is a hidden-state problem rather than a lead-time one.
- **L33: "whole-day context need not be tested, runctx covered it."** It is worth +0.001 to +0.002 through a regularised linear second stage. Small, but not zero. My guess for the U-Net failure is that day-constant inputs let the network memorise days; I did not test that.
- **L38, L57: single-member "alone" scores as a guide.** Members that score 0.37 alone add as much to the blend as members at 0.42. Judge candidates by blend gain only.
- **Confirmed, not wrong:** cross-fitted weights are unreliable because the folds want different weights (L57); May bias does not transfer to June (L29); the sample submission is the training climatology.
- **Warning for T22d:** `AnEnR_vm_val.npy` (the non-forward file) takes weight 1.0 and shows +0.073 in-fold on VM, which is not credible. Only `AnEnR_vmfwd_val.npy` is usable. With it, AnEnR adds nothing once zoo8 is in the blend (−0.0001 V1, +0.0003 VM).

## 4. What I could not verify

- **Transfer to the leaderboard.** The +0.008 public estimate rests on one earlier data point. C13h's own public score was not known to me.
- **The VM ensemble has 6 members and V1 has 15.** The VM gain is probably inflated by the weaker ensemble; the V1 number is the one to trust.
- **Lever 4** (stacking on out-of-fold U-Net residuals) and any U-Net that uses zoo8 as its base: no GPU here, no out-of-fold U-Net predictions exist.
- **Lever 3 on top of the new blend**: measured only against the old one.
- **Open-Meteo forensics (direction 3).** Two points remain open: whether WRF was forced by the 00 UTC cycle forecast while X after 05 UTC comes from later cycles, and whether X temperature carries an elevation correction. The web search returned only general documentation. The seams in X are small (L35), so I expect little here.
- **Literature (direction 4).** Three searches found no 2024–2026 recipe that beats a residual U-Net plus linear members at about 120 training days. The closest idea, hour-specific regression equations, is classical MOS practice and is what lever 1 does.
- **What the 0.52 teams do.** No public trace. Given the error structure, extra GFS variables would be the obvious route, and rule 7c forbids them.
- **The hidden-state explanation** in section 1 is an inference from the error statistics, not a tested fact.

One line on stakes: the Kaggle component is 35 points proportional to the private score, so 0.51 versus 0.50 is about 0.7 points out of 100. Lever 1 costs an afternoon; beyond levers 1 and 2 the measured returns are small.
