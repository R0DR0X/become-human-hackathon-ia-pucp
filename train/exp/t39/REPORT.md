# T39 report: where the remaining U/V error lives and what can still move the score (Fable 5.2, round 2, 2026-11-29)

## Summary

- **I found no lever worth +0.01, and the measurements say why.** The best measured gain is **+0.0014 V1 / +0.0036 VM over the C15c analog** (per-variable weights plus a trimmed zoo, no new model). Expected public gain: about +0.001.
- **The wind error is mostly not a modelling gap.** About 70% of the U/V error variance is at scales below 30 km and half is below 15 km. At those scales the WRF anomaly itself decorrelates within 3 hours, and on V1 both model families explain only 8–18% of it (less than nothing on VM) and fail on the same days (error correlation 0.89–0.92).
- **The largest systematic component is seasonal drift of the period mean**, the same in every variable (11–17% of squared error in June, 23–38% in May). Nothing I tested predicts it without labels.
- 0.52 is not supported by any measured lever; my odds are about 10%. 0.53 is not reachable with official data and these tools.
- All gains below are against the C15a analog (V1 0.49308, VM 0.44189) unless stated; "p5" is the paired 10-day bootstrap. Scripts are in `/tmp/fable2/` (RAM-backed; copy them to `train/exp/t39/` to keep them). Nothing in the repository was touched.

## 1. Ranked plan

| # | Lever | V1 | VM | Expected public | Cost | Risk |
|---|---|---|---|---|---|---|
| 1 | **C17b**: per-variable weights + zoo5 (drop FBn3, HLa, HLb) | +0.0013 (p5 +0.0001); vs C15c **+0.0014 (p5 +0.0007)** | +0.0050 (p5 +0.0042); vs C15c **+0.0036 (p5 +0.0030)** | +0.001 (0 to +0.002) | 15 min CPU, one slot | Low; weights were chosen looking at both folds |
| 2 | Random-feature (nonlinear) hour-local members, **RH and T only** | +0.0005 (p5 +0.0003) for one member replacing HLb | +0.0011 (p5 +0.0008) | +0.0005 to +0.001 on top of #1 | 20 min CPU | Medium: three such members at 3/8 of the zoo hurt wind (U +0.003, V +0.004 in r) and lose −0.0012 on V1 |
| 3 | T38 stacking (running) | not measured | not measured | at most +0.004 by the correlation bound below | GPU, already spent | Medium |
| 4 | Recency in the U-Net family (loss weights exp(−age/45 d), 2 seeds × 2 folds) | indirect only: a ridge on the recent half of the days beats the full-data ridge inside the blend, +0.0003 | +0.0004 | 0 to +0.002 | 0.5 GPU-h | High: covariate-shift weights lost −0.02 on a single U-Net (L13) |

### What I measured and ruled out

- **Reweighting what exists.** In-fold optimal weights per variable over all 11 members: V1 +0.0028, VM +0.0145; per hour × variable +0.0054 / +0.0190. Cross-applied: V1 −0.008 to −0.012, VM +0.003. Both folds give zero weight to FBn3, HLa and HLb and put the zoo weight on HLc5, HLg_lag6, GLtau30, HLd_tau30 and HLf_lag0.
- **More U-Net members.** From the error covariance of the 15 V1 members (pairwise error correlation 0.94), 20 → 40 members is worth +0.0001 and 20 → infinity +0.0003.
- **Ridge penalty.** λ = 1 is better alone than λ = 0.03 (0.425 vs 0.402 on V1) and worse in the blend (−0.0004 V1, −0.0002 VM). Smaller λ (0.003, 0.01) is flat (±0.0001). A per-variable λ is −0.0002 on V1 and +0.0002 on VM.
- **Spatially varying shrinkage of the wind.** Per-pixel slope of truth on prediction, fitted on one fold and applied to the other: −0.002 to −0.007 on V1, −0.0009 to +0.0003 on VM. The slope maps of the two folds correlate 0.13 (U) and 0.09 (V). With pixels classed by training variance the blend is already calibrated (slopes 0.96–1.04 on V1).
- **Covariate-shift (density-ratio) day weights in a ridge member.** +0.0005 on V1, −0.0001 on VM. No pass.
- **Bagging.** The mean of two half-data ridges equals the full-data ridge (−0.0001 V1, +0.0003 VM).
- **Separate weights for the period mean and the day-to-day part.** The day-to-day weights agree across folds and are already near optimal (0.5/0.5 gives +0.0008 V1, 0.0000 VM). The period-mean weights disagree in sign: more zoo is −0.0013 to −0.0116 on V1 and +0.0030 to +0.0070 on VM.

### Structure of the U/V error (C15a analog, hours other than 00 UTC)

| Quantity | V1 U | V1 V | VM U | VM V |
|---|---|---|---|---|
| Error variance below 30 km / below 15 km | 71% / 50% | 67% / 48% | 67% / 47% | 68% / 48% |
| Error variance in the domain mean | 3% | 3% | 4% | 2% |
| Share of the truth's day-to-day variance left unexplained, 30 km blocks / below 15 km | 0.53 / 0.82 | 0.78 / 0.92 | 0.97 / 1.10 | 1.17 / 1.24 |
| Truth anomaly autocorrelation below 15 km, 3 h / 24 h | 0.44 / 0.18 | 0.43 / 0.18 | 0.33 / 0.13 | 0.34 / 0.13 |
| Error correlation between ens and zoo8, day-to-day part | 0.89 | 0.90 | 0.92 | 0.92 |
| Squared error in the period mean (hour × pixel) | 11% | 12% | 23% | 29% |

- **Direction versus speed.** The vector error splits 49% speed / 51% direction on V1 and 46% / 54% on VM. Neither dominates, so a direction-only or speed-only model has no special target.
- **Calibration.** Predicted anomalies have 0.5–0.75 of the truth's standard deviation, with slopes between 0.86 and 1.17 on V1 and no pattern shared by the folds. The blend behaves like a conditional mean; shrinking or inflating it does not help.
- **Geography.** The error is concentrated on the Pacific slope: the west half has r(U) 0.71 and r(V) 0.83, the east half 0.52 and 0.64 (V1). The 5% of pixels with the highest training variance hold 16–19% of the wind squared error, with ordinary skill there (correlation 0.71 U, 0.54 V). They are high-variance pixels, not badly modelled ones.
- **21 UTC V.** Predicting the fold's own hour-pixel mean, which is an oracle, would score r = 0.92 on V1; the blend scores 0.87. On VM the oracle scores 0.95 and the blend 1.00. Of the 21 UTC V error, 60% (V1) to 71% (VM) lies outside the top 20 training EOFs; inside the top 7 (V1) the predicted and true coefficients already correlate 0.5–0.8. There is no low-dimensional pattern left to fit.
- **Sample size.** Halving the training days raises a ridge member's wind r by 9–13%; the older half alone scores 0.088 on V1 against 0.356 for the recent half. The effective sample is about 100 recent days, which is why anything nonlinear or domain-wide overfits (L69, L70).
- **Bound for any new family.** A third family as good as the zoo and correlated 0.9 with the other two lowers the squared error by about 1.7%, which is about +0.004 in score. This caps T37 and T38.

My reading: the day-to-day wind error is dominated by small-scale variability of the 3 km WRF runs that the 0.25° surface fields do not determine. Emulator studies report the same limit: internal variability is larger at fine scales and dominates the uncertainty ([Rampal et al. 2025](https://arxiv.org/html/2507.06527v1); [Annau et al. 2023](https://arxiv.org/abs/2302.08720)).

## 2. Best next experiment: C17b

No new model; the full-data zoo refit already exists (`train/exp/t29/zoo.py`, 12 min).

1. **zoo5** = equal mean of HLc5, HLd_tau30, HLg_lag6, GLtau30 and HLf_lag0 (float32 members from `zoo.fit_zoo`), RH clipped to [0, 100]. FBn3, HLa and HLb are left out.
2. **Weights per variable** on [ens, zoo5, LGBr]:

   | Variable | ens | zoo5 | LGBr |
   |---|---|---|---|
   | RH | 0.55 | 0.45 | 0 |
   | T | 0.40 | 0.45 | 0.15 |
   | U | 0.55 | 0.30 | 0.15 |
   | V | 0.55 | 0.35 | 0.10 |

3. Then the 00 UTC model with the C13h alphas and the RH clip, as in C15a.
4. **Validation.** Members from `out/t29/m_*_{V1,VM}.npy`, `t8_eval.BASE` means, `out/t22b/LGBr_*_val.npy`, `out/t25/H00_*`. Expected scores: **V1 0.49442, VM 0.44690**. Every 5-day block is positive against C15c on both folds (V1 +0.0004 to +0.0033, VM +0.0018 to +0.0048). The fitter needs per-variable fixed weights; a direct materialised blend is enough (`/tmp/fable2/f1.py`).
5. **Pass bar.** At least +0.001 on both folds against the C15c analog with p5 above 0. Then build the test CSV with ens20, zoo5_full, LGBr_full and h00_full and submit one slot.
6. **Control, only if a slot is free.** C17a is the same with zoo8: +0.0008 V1 (p5 +0.0003), +0.0030 VM against C15c.
7. **Optional C17c.** For RH and T only, add three random-feature members to zoo5; keep zoo5 for U and V. Each member is the HLb design plus 300 cosine features of the top 12 whitened principal components of the group design (bandwidth 2√12, λ 0.03; `/tmp/fable2/x5.py`). Estimated from the per-variable r changes, not run as one blend: +0.0016 V1, +0.0057 VM against C15c.

Most of the gain is T (r −0.004 on V1, −0.009 on VM against C15c). Both folds agree that the U-Nets deserve less weight for T and that LGBr helps T.

**Final pair.** C15c stays as the validated choice. C17b takes the second place only if its public score is within −0.001 of C15c.

## 3. Earlier conclusions that are wrong

- **T28 (my own report): "the remaining error is a hidden large-scale state; 30 km block means hold 30–59% of the squared error."** For the wind the 30 km share is 29–33%, and the larger part sits below 15 km with almost no persistence. The hidden-state reading fits RH and T better (30 km blocks plus domain mean hold 43–58% of their error) than U and V.
- **L75: "wind holds most of the remaining score."** It holds most of the remaining r, but little of what is reducible. The one measured gain is in T.
- **L57, E5: "the folds want different weights because VM has 6 U-Nets and V1 has 15."** The member count is worth +0.0002. The disagreement is entirely in the period-mean part: the VM U-Nets, trained to April, have a mean error of 0.27 (RH) and 0.37 (T) in r units against 0.19 and 0.28 for the zoo, while on V1 the U-Nets have the better mean for RH (0.14 against 0.20) and about the same for T, U and V. Day-to-day weights agree.
- **T28: "judge members by blend gain, not alone score."** Confirmed and stronger: the blend prefers members that are under-regularised and worse alone.
- **L24: "wind shrink rejected."** Still right, and it extends to per-pixel and per-hour shrinkage.
- **Experiments table: "recency helps V1 but not the LB, dropped."** For the ridges, recency is the dominant data effect (older half 0.088 alone, recent half 0.356). T37's recency variants are the right place for it.

## 4. What I could not verify

- **T37 and T38 results.** I did not duplicate them. The correlation bound says at most about +0.004 each, and they overlap.
- **C17b weights are fold-informed.** I chose them from the per-variable surfaces of both folds, so +0.0014 / +0.0036 is optimistic. The transfer ratio from validation to public has been about 0.8–0.9 (C11b, C13h, C15a).
- **Lever 4** (U-Net recency) needs a GPU. The evidence is indirect and one earlier result (L13) points the other way.
- **The noise-floor reading** is an inference from scale, persistence and cross-family error correlation. Proving it would need a second WRF run with perturbed initial conditions, which does not exist.
- **Whether July drifts like June or like May.** The period-mean error is 2–3 times larger on VM. The public scores (C15b < C15a < C15c) sit between the folds, closer to V1. A solar-geometry feature cannot be validated: declination is monotonic over the training period, so it is confounded with a time trend, and trend corrections lost on V1 (L29).
- **What the 0.52 teams do.** Still no public trace. Extra GFS variables remain the only route consistent with this error structure, and rule 7c forbids them.

One line on stakes: +0.001 on the private score is about 0.07 points of 100. The product is 45 points.
