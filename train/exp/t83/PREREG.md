# T83 pre-registration: 00 UTC RH rebuild and validation-fitted λ·D (S41, T82 levers 1-2)

Written on 2026-12-02 before any T83 scoring. Nothing below changes after the validation kernel `bh-t83-val` runs.
Inputs reused: t25 (h00.py with rh_phys), t62/t66/t78 (C19 / C20d analog on V1, VM; t66 V2 analog), t63/t68 (D and
the λ·D algebra), t66 build (C20d / C20dm members).

## Folds and the reference

- V1: train ≤ May 31, validate June (29 days). VM: train ≤ Apr 30, validate May (30 days).
- V2: train ≤ Jun 15, validate Jun 16-30 (14 days). As in t66_val, the U-Net slot (ens20 + Da) and LGBr are the V1-fold
  predictions restricted to Jun 16-30; the zoo (base + DRY_tau10), the 00 UTC model, the rollout and the gate distance
  are refitted on ≤ Jun 15.
- Reference = the C20d analog of each fold (t78_val `build(Z10, W19)`; t66_val `add_tau10` on V2). It must reproduce
  V1 0.4983326, VM 0.4514645 (bh-t78-val) and V2 0.4981375 (bh-t66-val add_tau10) within 2e-6.

## Item 1: 00 UTC RH rebuild (candidate C26)

C26 analog = C20d analog with four changes, all at RH 00 UTC except (d):

- (a) the 00 UTC model for RH = `h00.fit_h00(..., lam=0.01, rh_phys=True)` on the fold's training 00 UTC frames
  (T/U/V channels are identical to the rh_phys=False model; checked).
- (b) in the non-h00 share at 00 UTC, RH only, the zoo weight is set to 0 and its weight goes to the U-Net slot (in the
  analog half to ens20 and half to Da, in the build to SLOT). LGBr (0) and the rollout (0.15) keep their weights.
  The 03-21 UTC weights and the other variables are unchanged.
- (c) α_RH is refitted by least squares on the 00 UTC RH rows: α = Σ(Y − B)(H − B) / Σ(H − B)², clipped to [0, 1],
  where H is the rh_phys 00 UTC prediction and B the non-h00 RH blend of (b) (members RH-clipped). Rows are pooled over
  V1 ∪ V2. Leave-block-out: blocks are the calendar 5-day blocks of June (days 1-5, 6-10, ..., 26-30). A held-out block
  is removed from both folds; its V1 and V2 rows get the α fitted on the other 5 blocks. The headline V1 and V2 numbers
  use these LOBO α. The build α (α_build) is the pooled fit on all 6 blocks. VM is not in the fit and uses α_build.
  T, U and V keep the C17b alphas.
- (d) the rollout member is re-run with its initial 00 UTC state from the rh_phys=True 00 UTC model. The inner λ choice
  model inside the rollout also uses rh_phys=True. The rollout is coupled across variables, so the rollout output
  changes for every variable. The blend weights stay RH/T 0.15, U 0, V 0.10, so U is unchanged.

Reported per fold (V1, V2, VM): the final-blend 00 UTC RH r = RMSE/C_RH on the 00 UTC rows for the C20d and C26
analogs, Δr00 = r00(C20d) − r00(C26) (positive = better), score gain, per-variable gain (−dr_v / 4), day-bootstrap p05
(10 days, 10^4 draws, seed 0) and 5-day block gains. Diagnostics (not gating): (a) alone, (b) alone, (a)+(b)+(c)
without (d), α vertex per fold, C26 with α_build in sample.

Kill rule (the parent's wording, read literally): **kill if (Δr00_V1 < 0.015 and Δr00_V2 < 0.015) or VM gain < −0.0015.**
The strict reading (kill if either Δr00 < 0.015) is reported too. If the two readings disagree, C26 is built and
flagged for the parent.

## Item 2: validation-fitted λ·D (candidate C26v)

- D_f = mean over the fold's validation days of (ZA − SLOT) per scored hour × pixel × variable. ZA is the C19 zoo slot
  (zoo5 a1 at 03-21 UTC, zoo5 b0 at 00 UTC) and SLOT = 0.5 ens20 + 0.5 Da (RH-clipped members). D needs no labels.
- Base Q = the C20d analog (final, after the gate and the RH clip). Three groups: g1 = RH at 00 UTC, g2 = RH at 03-21
  UTC, g3 = V at all scored hours. T and U are not shifted.
- λ_g = Σ_g (Y − Q)·D / Σ_g D², clipped to [−0.5, 0.5] (the t63 LAM_MAX). Shifted prediction = Q + Σ_g λ_g D_g, then RH
  clipped to [0, 100].
- Per fold f ∈ {V1, V2}: the full-fold vertex λ_f and its in-sample gain; leave-block-out within the fold over
  t50_lib.blocks5 (V1 6 blocks, V2 3 blocks): λ fitted on the other blocks, applied to the held-out block. The LOBO gain
  is the score of the LOBO-shifted prediction minus the base.
- λ_val = the pooled vertex over V1 ∪ V2 (sums of numerators and denominators of both folds), clipped to [−0.5, 0.5].
  VM: the gain of λ_val with VM's own D (information only) and the VM vertex.
- Build rule: λ_val(RH 00) < 0 and λ_val(RH 03-21) < 0, and the LOBO gain is ≥ +0.0003 on V1 and on V2. Then
  C26v = C20d + λ_val·D, with D from the C19 test members (ZOOA1 − SLOT, as C20dm), rounded to 3 decimals, RH clipped.

## Both (candidate C26b)

The same item-2 procedure on the C26 analog base (LOBO α) gives λ_val(C26). C26b = C26 + λ_val(C26)·D is built only if
item 1 is not killed and the item-2 build rule holds on both the C20d base and the C26 base.

## Candidates (bh-t83-build, Kaggle CPU; never submitted)

- C20d and C20dm are rebuilt from bh-t62-build `t62_members.npz` and the bh-t66-build `t66_zoo.npz`. Their csv sha256
  must equal train/exp/t66/out/bh-t66-build-add_tau10/out/C20d.zip and C20dm.zip.
- C26 = C20d + item 1 with α_build (test: h00 rh_phys=True refit on all training 00 UTC frames, rollout re-run on the
  test period from it, zoo weight 0 at 00 UTC RH, α_RH = α_build).
- C26m = C26 + the C19m public shift (λ RH −0.2534, V +0.1102, D from the C19 members), RH clipped.
- C26v = C20d + λ_val·D (item 2). C26b = C26 + λ_val(C26)·D.
- Sanity checks (columns, ids, row count, finite values, RH in [0, 100]) and sha256 for every zip. The rerun of the
  original rollout (rh_phys=False) must match the stored C19 AR (max |Δ| < 1e-3).
