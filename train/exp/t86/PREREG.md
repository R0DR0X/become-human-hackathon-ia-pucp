# T86 pre-registration: zoo fixes (S41, S42; Opus audit + Sonnet, L138)

Written on 2026-12-02 before any T86 scoring. Nothing below changes after the validation kernel `bh-t86-val` runs.
Code reused unchanged: t29 `zoo.py` (Context, ZOO), t43 `zoo43.py` (a1 fits), t66 `t66_lib.py` (member66 arithmetic,
dry weights, config_zoo), t74 (dry-tail fold DT), t66/t78/t74 validation analogs (V2, V1, VM, DT), t63/t78 builds.

## Reference: the C20d analog per fold

C20d analog = t78_val `build(Z10, W19)`: [ens20, Da3, zoo, LGBr, rollout] with rollout weights RH/T 0.15, U 0, V 0.10,
C17b 00 UTC alphas, U/V distance gate (κ 0.12, d0 1.5); zoo Z10 = 00 UTC rows from the plain zoo5, 03-21 UTC rows =
RH-clipped mean of the 5 zoo5 a1 members and DRY_tau10 (`t66_lib.config_zoo("add_tau10")`).

| Fold | Train | Scored | U-Net slot, LGBr | Check |
|---|---|---|---|---|
| V1 | ≤ May 31 | June (29 days) | V1 fold | C19 0.497853 (bh-t62-val), C20d 0.4983326 (bh-t78-val) |
| V2 | ≤ Jun 15 | Jun 16-30 (14 days) | V1-fold predictions on Jun 16-30 (t66_val) | C19 0.4974394, C20d 0.4981375 (bh-t66-val) |
| VM | ≤ Apr 30 | May (30 days) | VM fold | C19 0.451038, C20d 0.4514645 |
| DT | all training days except the 19 dry-tail days and 5 buffers (t74) | the 16 held-out May/June days | May days from VM, June days from V1 (t74_val) | C19 0.5115194 (bh-t74-val) |

Zoo, 00 UTC model, rollout and gate distance are refitted on each fold's training rows. All checks within 2e-6.
Gains are on the official metric over all scored rows of the fold, vs the C20d analog. **U and V of every variant are
bit-identical to the C20d analog** (only the RH and T channels of the zoo change; the clip touches RH and T only);
this is asserted. Reported per variant and fold: score, gain, per-variable gain −dr_v/4 (sums to the gain), dr, paired
day-bootstrap p05 (10 days, 10^4 draws, seed 0), block gains (5-day blocks; DT: its calendar runs), and for V1 and V2
the per-hour Δr of RH and T.

## (a) Boundary bias diagnostic, then local-linear hour members

Diagnostic (V1 fold fits, before any LL fit): for each zoo5 member (base a1 and DRY_tau10 weights) and each scored
hour h = 03..21, the in-sample mean residual (Y − G) − fit at exactly hour h over the V1 training rows of hour h,
weighted by the fit's own row weights at h (recency × dry weight; the hour Gaussian is 1 there), averaged over all
pixels. Also reported: unweighted mean, and the pixel RMS of the per-pixel weighted mean.

**Trigger:** any hour-local member (HLc5, HLd_tau30, HLg_lag6, HLf_lag0; base or tau10 weights) with
|bias| > 0.3 (RH, %) or > 0.05 (T, K) at 03 or 21 UTC. GLtau30 (one global fit, hour harmonics) is reported but cannot
trigger (the LL terms only exist in hour-local fits). If not triggered, item (a) is "not triggered" and no LL member is
fitted.

LL member: the hour-local a1 fit with two extra columns, d = hour − h (non-circular, as a1) and d², standardised like
every column but **unpenalised** (penalty matrix lam·Σw·diag(1, …, 1, 0, 0)); prediction at d = 0. Applied at every
scored hour 03-21 of the 4 hour-local members, in both the base and the DRY_tau10 fits; GLtau30 unchanged.

## (b) DRY_tau10 penalty scaled by n_eff

DRY_tau10 refitted with λ' = λ · n_eff(base) / n_eff(variant) in every fit (group × hour; GLtau30: its one global
fit), n_eff(w) = (Σw)²/Σw² over the fit's training rows, base = the member's own weights without the dry weight,
variant = base × e_tau10. Penalty lam' · Σw · I as before. The base members are unchanged.

## (c) Soft saturation and output range clip (RH/T)

- **c-sat.** Every GFS input column of every zoo5 design (4 variables × cells × lags; not the GLtau30 harmonics) is
  transformed with per-hour-of-day bounds lo_h, hi_h = the p0.5 / p99.5 of that column over the fold's training rows of
  hour h (sd_h = their sd): inside [lo, hi] unchanged; beyond, the excess e passes through a square root,
  x' = hi + sd_h·(√(1 + 2e/sd_h) − 1) (mirror below lo). This is sign·√ of the excess in sd units made C¹ at the bound
  (slope 1 at e = 0, √ growth beyond): the literal √ of a raw excess would expand excesses below one unit (0.25 K →
  0.5 K), which is not a saturation. Training and prediction rows get the same transform. Applied to the base and
  DRY_tau10 members; the resulting zoo is used for the RH and T output channels only.
- **c-clip(m).** The final RH and T (after blend and gate; for C20dm-based builds after the period-mean shift) are
  clipped per pixel × scored hour to [min − m·sd, max + m·sd] of the fold's training WRF at that hour (all 8 scored
  hours), then RH to [0, 100]. m ∈ {0.5, 1}; m* = the m with the larger mean of the V1 and V2 gains of c-clip alone
  (tie → 1).
- Item (c): the parts with a pass (rule below). Both pass → c = c-sat + c-clip(m*) if that passes, otherwise the part
  with the larger mean(V1, V2) gain. One passes → that part. None → (c) fails.

## Pass rule (each item; the combination)

**pass ⇔ V1 gain ≥ +0.0003 and V2 gain ≥ +0.0003 and DT gain ≥ 0 and VM gain ≥ −0.0015.**
p05 and blocks are reported, not gating. Caveats fixed now: V2 days are a subset of V1 days (different training
cut), and DT shares 14 days with V1, so the folds are not independent; m* is chosen on V1 + V2.

Combination: if ≥ 2 items pass, the union of their changes (zoo-level a, b, c-sat combine inside the members; c-clip
with m* on top). Built only if the combination itself passes. All 8 zoo-level subsets × {no clip, m 0.5, m 1} are
scored and reported (most of them as information only).

## Build (Kaggle CPU kernel bh-t86-build, only for passing items)

From bh-t62-build `t62_members.npz` and bh-t66-build v2 (add_tau10) `t66_zoo.npz`, `C20d.zip`, `C20dm.zip` (all
sha256-checked): rebuild C20d (csv sha256 = the csv of C20d.zip) and C20dm (csv sha256 = the csv of
`train/exp/t66/out/bh-t66-build-add_tau10/out/C20dm.zip`). Zoo refit on all training days: base and DRY_tau10 checked
against ZOOA1 and ZN (max |Δ| < 1e-2), plus the variants of the passing items. Candidate zoo at 03-21 UTC, RH/T
channels only: (5·ZOOA1' + DRY')/6 RH-clipped (ZOOA1' = the stored ZOOA1 unless a or c-sat changes the base);
00 UTC rows and U/V = ZN. Then the C20d assembly and gate (t63 rebuild_c19 arithmetic), and the clip if part of the
item (bounds from all training days).
`C27z<items>` = on C20d; `C27zm<items>` = C27z<items> + the C19m shift (λ RH −0.2534, V +0.1102, D from the C19
members), RH re-clipped to the range bounds if c-clip is part of the item, then RH to [0, 100]. Sanity checks
(columns, ids, rows, finite, RH in [0, 100]), U and V identical to C20d / C20dm, sha256 of csv and zip.
