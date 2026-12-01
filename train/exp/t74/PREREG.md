# T74 pre-registration: cycle seams, scale-separated weights, dry-tail RH rule (S36)

Written 2026-12-01 before any T74 scoring. The only T74 output seen before this file is the GFS-only probe
`bh-t74-probe` (no WRF target, no score): seam RMS by hour, daily domain-mean GFS RH and the dry-tail fold membership.
Nothing below changes after `bh-t74-val` runs.

## Reference

The **C19 analog** of `train/exp/t71/t71_eval.py` (= `t62_val` "C19"): [ens, Da3, zoo5 a1, LGBr, R] with rollout
weights RH/T 0.15, U 0, V 0.10, C17b 00 UTC alphas, then the U/V distance gate (κ 0.12, d0 1.5) from the U-Net slot
S = 0.5 ens + 0.5 Da3 to the zoo slot Z = zoo5 a1. It must reproduce bh-t62-val (V1 0.497853, VM 0.451038) within
1e-6. Gains are on the official metric over all scored rows of the fold. Reported with each gain: per-variable dr,
the paired day-bootstrap p05 (10-day draws, 1e4, seed 0), and the 5-day block gains.

Build gate for every item (from the task): **V1 gain ≥ +0.0005 and VM gain ≥ −0.0015**, using the numbers named
below as the item's gate numbers. A passing item gets candidates on top of C20d (clean) and C20dm on Kaggle CPU.

## Probe facts (GFS only)

- Seam RMS of the interpolated-GFS second difference relative to the median of the other hours (train): 06 UTC
  ≈ 1.0 for every variable; 12 UTC RH 1.6, T 3.5; 18 UTC RH 1.5, T 1.9; U and V ≈ 1.0 everywhere. The 12-13 UTC and
  23 UTC peaks also coincide with sunrise and sunset (07 and 18 local time), so the raw peaks do not prove stitching.
  The test is still run as specified.
- Dry tail (t74_lib.dry_tail, 15 % of 123 training days, runs ≥ 2 days): 19 held-out days in 4 blocks, Feb 22-24,
  May 29-30, Jun 1-9 and Jun 23-27. Buffers: Feb 21, Feb 25, May 28, Jun 10, Jun 28. Only 26 % of these days lie in
  Jun 16-30 (rule: collapse if ≥ 75 %), so the fold **does not collapse to V2** and is built as its own fold "DT".

## (a) Cycle-seam increments

- J_c = X(c) − [2 X(c−1) − X(c−2)] on the interpolated GFS (WRF grid), c = 06, 12, 18 UTC, inside each day. It is set
  to the training mean when a needed hour is missing. The training mean of J_c is subtracted per c, pixel and
  variable. Per variable there are 5 features: the domain mean and the first **4** principal components. The PCA is
  fitted on the centred J of the fold's training days, pooled over c. Each feature is divided by its training sd.
  The cumulated features are K_h = Σ_{c ≤ h} J_c features, zero before 06 UTC. That gives 20 features per row.
  Basis, means and sds use the fold's training GFS only.
- **Kill test (V1).** Target: the C19-analog residual Y − Q at 09, 12, 15, 18 and 21 UTC, as 30 × 21 km block means
  (7 × 5 blocks of 10 × 7 pixels; 140 outputs per row). Model: one ridge per scored hour, no intercept, on the 20
  features (V1-fold basis). λ = g·n with g chosen by GCV on the current window from {0.01, 0.03, 0.1, 0.3, 1, 3, 10,
  30}, outputs weighted 1/C_v². Expanding window: each June day is predicted from all May days (VM-analog residuals,
  out of sample for their own fold) plus the June days before it.
  - Explained fraction f = 1 − Σ_v SSE_v(r − p)/C_v² ÷ Σ_v SSE_v(r)/C_v² over the predicted rows (per-variable
    values are also reported).
  - Blend gain: Q + block-constant p at 09-21 UTC (RH clipped) vs Q on V1.
  - **Killed if f < 0.03 or the blend gain < +0.0005.** Diagnostics only: VM-only expanding window (VM basis, the
    first 5 May days used as warm-up), and the expanding-mean (intercept-only) explained fraction.
- **Stage 2 (always computed; gates only if the kill test is survived).** SEAM = HLd_tau30 a1 (`t74_lib.member74`)
  with the 20 cumulated features appended to every group's design. The zoo slot at 03-21 UTC is the RH-clipped mean of
  the 5 zoo5 a1 members and SEAM (6 members; the gate acts on that slot). Gate numbers: its V1 and VM gains vs the C19
  analog. A killed item is not built, whatever its stage-2 numbers.

## (b) Scale-separated member weights

- D = Z − S on scored rows. L(D) = 30 × 21 km block means, block-constant; H(D) = D − L(D). At 03-21 UTC:
  Q_δ = Q + δ·L(D) − δ·H(D) = Q + δ·(2 L(D) − D) for the variables of a group. This moves zoo weight +δ on the
  low-pass and −δ on the high-pass, with the opposite move for the U-Net slot. The 00 UTC rows are unchanged.
- Options per group (RH/T, U/V): δ ∈ {−0.15, 0, +0.15}.
- **Leave-block-out choice** over the 12 five-day blocks of V1 and VM: for each held-out block, each group takes the δ
  that minimises the mean over the group's variables of the pooled RMSE_v/C_v on the other 11 blocks (ties go to the
  smaller |δ|, then to −). The held-out predictions are assembled into one V1 and one VM prediction.
  **Gate numbers: the LBO V1 and VM gains.** Also reported: the all-blocks choice (used by the build) with its
  in-sample gains, and every δ per group and fold.

## (c) Dry-tail fold and RH rule

- Fold DT: train on all training days except the 19 held-out days and the 5 buffers. Scored days are the 16 held-out
  days of May and June. Feb 22-24 are held out of training but not scored, because no out-of-sample U-Net or Da
  prediction exists for February. The zoo (b0 + a1), the 00 UTC model, the rollout and the gate distance are refitted
  on the DT training days. ens20, Da3 and LGBr come from the fold where the day is out of sample (May days from VM,
  June days from V1).
- Rule: a_d = (RH̄_d − μ)/σ, the daily domain-mean interpolated GFS RH anomaly against the fold's training days
  (V1: ≤ May 31; VM: ≤ Apr 30; DT: DT training days; build: all training days).
  s_d = clip(κ·max(0, −a_d − 1), −w_S, w_Z), with w_S = 0.4675 and w_Z = 0.3825 (the C19 RH weights of the U-Net slot
  and the zoo). At 03-21 UTC, RH only: Q + s_d·(S − Z). κ > 0 moves RH weight from the zoo to the nets on dry days.
- κ is chosen on DT from {−0.30, −0.25, …, +0.30} to maximise the DT score (ties go to the smaller |κ|). Reported: the
  DT gain at that κ (in-sample), a leave-one-block-out DT gain over its 3 scored blocks, the V1 and VM gains at the
  chosen κ (**gate numbers**), the V1 gain on the June days outside DT, and the full κ curve per fold.
- Caveat fixed now: V1 shares 14 days with DT, so its gain is not independent of the κ choice. The V1 gain outside
  DT is reported next to it.

## Build (Kaggle CPU, only for passing items)

- From bh-t62-build `t62_members.npz` and bh-t66-build (v2, add_tau10) `t66_zoo.npz`, `C20d.zip` and `C20dm.zip`:
  rebuild C20d (rebuild_c19 with ZOOA1 → ZN). Its csv sha256 must equal the csv inside C20d.zip. Rebuild C20dm
  (the C19m shift: λ RH −0.2534, V +0.1102, D from the C19 members). Its csv sha256 must equal the csv inside
  `train/exp/t66/out/bh-t66-build-add_tau10/out/C20dm.zip`.
- Candidates `C24<item>d` (on C20d) and `C24<item>dm` (the same change plus the C19m shift). The change uses ZN as
  Z and the stored SLOT as S, with the all-blocks δ (b) or the DT κ (c, test anomalies against all training days).
  Each gets sanity checks (columns, ids, rows, finite, RH in [0, 100]) and the sha256 of the csv and the zip.
