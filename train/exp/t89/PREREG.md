# T89 pre-registration: anchor-regression zoo member, vapour-pressure RH blend, level-invariant member (S41, S42)

Written on 2026-12-03 before any T89 scoring. Nothing below changes after the validation kernel `bh-t89-val` runs.
Code reused unchanged: t29 `zoo.py` (Context, ZOO), t66 `t66_lib.py` (member66 arithmetic, dry weights, config_zoo),
t83 `t83_lib.py` (C26 analog: rh_phys rollout, 00 UTC weights, closed-form α), t25 `h00.py` (00 UTC model, `es`),
t50/t58 libs (members, scoring, bootstrap), t83 build (C26 / C26m2 assembly).

## Reference: the C26 analog per fold

C26 analog = t83_val item 1 exactly: the C20d analog ([ens20, Da3, zoo Z10, LGBr, rollout], rollout weights RH/T 0.15,
U 0, V 0.10, U/V distance gate κ 0.12, d0 1.5; Z10 = zoo5 a1 + DRY_tau10 at 03-21 UTC) with the 00 UTC RH rebuild
(h00 rh_phys=True, zoo weight 0 at 00 UTC RH moved to the U-Net slot, α_RH fitted on V1 ∪ V2 00 UTC RH rows with
leave-one-calendar-5-day-block-out for V1 and V2 and α_build for VM, rollout re-run from the rh_phys 00 UTC frame).

| Fold | Train | Scored | U-Net slot, LGBr | Checks (within 2e-6) |
|---|---|---|---|---|
| V1 | ≤ May 31 | June (29 days) | V1 fold | C20d 0.4983326, C26 0.4987663 (bh-t83-val) |
| V2 | ≤ Jun 15 | Jun 16-30 (14 days) | V1-fold predictions on Jun 16-30 | C20d 0.4981375, C26 0.4984814 |
| VM | ≤ Apr 30 | May (30 days) | VM fold | C20d 0.4514645, C26 0.4513530 |

Zoo, 00 UTC model, rollout, gate distance and α are refitted per fold as in t83_val. If a reference check fails the
verdicts are marked invalid and nothing is built.

Every variant changes RH and/or T only. **U and V of every variant are bit-identical to the C26 analog** (asserted
row for row). Reported per variant and fold: score, gain vs the C26 analog, per-variable gain −dr_v/4 (sums to the
gain), RH+T gain (= the gain, since U/V do not change), paired day-bootstrap p05 (10 days, 10^4 draws, seed 0), 5-day
block gains (t50_lib.blocks5) and positive blocks, and for V1 and V2 the per-scored-hour Δr of RH and T.

## (a) Anchor-regression zoo member (Rothenhäusler et al. 2021, arXiv 1801.06229)

Anchors A = 10-day block dummies, block id = floor(tsd / 10) with tsd = days since 2024-02-18 00 UTC (zoo.Context.tsd),
so blocks are Feb 18-27, Feb 28-Mar 8, ... . In every weighted ridge fit of each zoo5 member (the 4 hour-local a1 fits
at every scored hour 03-21 UTC and the GLtau30 global fit), after the member66 standardisation (weighted mean / sd,
weighted target mean rm), the standardised design Z and the centred target R − rm are transformed by
I − (1 − √γ)·Π_A, where Π_A replaces each row by the **weighted** mean (the fit's own row weights) of its 10-day block
over the fit's selected rows. With weights W this makes the weighted loss ‖(I − Π_A)e‖²_W + γ‖Π_A e‖²_W. Then the
member66 solve with the same penalty lam·Σw·I; the prediction is ((x − mu)/sd)·β + rm (intercept unchanged).
Row weights are the base member's (recency × hour Gaussian × a1 mask), **no dry weight**.

ANCH_γ = RH-clipped mean of the 5 anchor members. Zoo at 03-21 UTC (RH/T channels only) = RH-clipped mean of the
5 zoo5 a1 members, DRY_tau10 and ANCH_γ (7 equal entries; i.e. the anchor composite is added like add_tau10 added the
dry composite). 00 UTC rows and U/V channels of the zoo are the C26 analog's. γ ∈ {0, 3, 10}.

γ* = among the γ that pass, the one with the largest mean(V1, V2) gain; if none passes, (a) fails (the best-mean γ is
reported and used only for the informative combinations).

## (b) Vapour-pressure-consistent RH blend

T_RHw = the T channel blended with the **RH** member weights: at 03-21 UTC W19[RH] over [ens, Da, zoo, LGBr, rollout],
at 00 UTC α_RH·H0_T + (1 − α_RH)·blend with the C26 00 UTC RH weights (zoo 0), using the same per-row α_RH as the RH
channel (LOBO α on V1/V2, α_build on VM and the test). T_blend = the final T of the variant. Then

RH_final = clip(RH_blend · [es(T_RHw) / es(T_blend)]^κ, 0, 100), es = h00.es (Magnus, T in K), κ ∈ {0.5, 1},

at every scored hour, after the blend and the gate. κ* chosen like γ*.

## (c) Level-invariant hour-local ridge

Design: the HLd_tau30 member of zoo5 a1 (sig 2, lam 0.1, tau 30, 3×3 cells, lags −2..2, 00 UTC rows out of the
03-21 UTC fits, non-circular hour distance), fitted on anomalies: every GFS input field minus its 17×13 domain mean
(per row and variable), the target (Y − G) minus its 2450-pixel WRF domain mean (per row and variable), G = the
interpolated GFS minus its WRF domain mean. Prediction A = G_anom + fit at 03-21 UTC (no RH clip), recentred to zero
domain mean per row and variable. The absolute domain-mean level therefore never enters the member.

Member use (RH and T channels, 03-21 UTC only): with the blend Q (after the gate), its domain mean m(Q) and anomaly
Q − m(Q), the member enters at **pre-registered weight w = 0.15**:

Q' = (1 − w)·Q + w·(m(Q) + A) = Q + w·(A − (Q − m(Q))), then RH clipped to [0, 100].

The domain-mean level of the blend is unchanged; only the spatial pattern is pulled toward the level-invariant
member. w = 0.10 and 0.25 are reported as information only (never used for a verdict or a build).

## Pass rule (each item)

**pass ⇔ RH+T gain ≥ +0.0003 on V1 and RH+T gain ≥ 0 on V2 and VM gain ≥ −0.0015** (vs the C26 analog; U/V
bit-identical). p05 and blocks are reported, not gating. Caveat fixed now: V2 days are a subset of V1 days (different
training cut), so the two folds are not independent.

## Combinations

Order of application: zoo (a) → blend and gate → member (c) → RH factor (b). In combinations with (c), (c) is also
applied to T_RHw (it is a member with the same weight in both blends). All 4 multi-item subsets {ab, ac, bc, abc} are
scored with γ*, κ* (or the best-mean values when an item fails) as information. If ≥ 2 items pass, the union of the
passing items is built only if it passes the same rule itself.

## Build (Kaggle CPU kernel bh-t89-build, only for passing items)

Inputs (sha256-checked): bh-t62-build `t62_members.npz`, bh-t66-build v2 (add_tau10) `t66_zoo.npz`; competition
data. C26 rebuilt exactly as t83_build (h00 rh_phys refit on all training 00 UTC frames, rollout re-run from it,
α_RH = 0.7049391116252829, zoo 0 at 00 UTC RH) and C26m2 = C26 + the C19m shift without its 00 UTC RH part
(RH −0.2534·D at 03-21 UTC, V +0.1102·D at all hours, D from the C19 members), RH clipped. Their csv sha256 must equal
the csvs in train/exp/t83/out/bh-t83-build/out/: C26 3ef9a8888a661ff2…, C26m2 f806af19b27efc9f…; otherwise stop.

Zoo refit on all training days (t89 member with base / tau10 / anchor names; base checked against ZOOA1 and the
add_tau10 zoo against ZN at 03-21 UTC, max |Δ| < 1e-2), LI member refit on all training days.
`C28<items>` = C26 + the passing item(s) (zoo at 03-21 UTC RH/T = clip((5·ZOOA1 + DRY + ANCH_γ*)/7); (c) with
w = 0.15; (b) with κ*), U/V identical to C26. `C28<items>m2` = C28<items> + the C26m2 shift (same D and λ), RH
clipped, U identical to C26m2. Sanity checks (columns, ids, rows, finite, RH in [0, 100]), sha256 of csv and zip.
Nothing is submitted or made public.
