# T66 pre-registration: dry-regime zoo member (S32, T61 option 3)

Written on 2026-12-01, before any T66 scoring. Nothing below is changed after the validation kernel runs.

## Why

The wet-to-dry onset is near 2024-05-26 (L94: WRF−GFS RH offset −9.3 from May 26). The test month (July) is drier
still (L110: the test-period RH mean sits closer to the networks than to the ridge zoo). The zoo weights every
training day the same, apart from the 30-day recency of HLd_tau30 and GLtau30. A zoo refit that puts more weight on the
dry-regime days may track July better.

## Dry-regime member

DRY_x is zoo5 a1, the C19 zoo slot, refitted with an extra per-row weight e_x(t) on the training rows. The members are
HLc5, HLd_tau30, HLg_lag6, GLtau30 and HLf_lag0. The 4 hour-local members use the a1 fits at 03..21 UTC:
non-circular |hour − h|, with the 00 UTC rows excluded. GLtau30 is the global t29 fit. e_x multiplies each member's own
weights (hour Gaussian, recency exp(−age/30) where the member has it). Everything else is unchanged: design, 1e-4
row threshold, standardisation, penalty, solve and RH clip. The dry weights are:

| x | e_x(t) for t ≥ 2024-05-26 00 UTC | e_x(t) for t before |
|---|---|---|
| w3 | 3 | 1 |
| w10 | 10 | 1 |
| tau10 | 1 | exp(−(onset − t) / 10 d) |
| tau20 | 1 | exp(−(onset − t) / 20 d) |

DRY_x = the RH-clipped mean of the 5 refitted members at 03..21 UTC. The 00 UTC zoo rows are not refitted. They stay
equal to the C19 zoo (the 00 UTC model overrides most of them anyway).

## Use: 8 configurations

- `add_x`: DRY_x as a 6th zoo member with equal weight. The zoo slot is the RH-clipped mean of the 5 zoo5 a1 members
  plus DRY_x, which equals (5·ZOOA1 + DRY_x) / 6.
- `rep_x`: DRY_x replaces the zoo slot at 03..21 UTC.

Everything else is as in C19: the blend weights with the U rollout weight at 0, the rollout slot, LGBr, the 00 UTC
model and alphas, and the U/V distance gate (κ 0.12, d0 1.5). The gate moves weight from the U-Net slot to the zoo
slot of the configuration.

## Validation (Kaggle CPU kernel bh-t66-val)

- V2 fold: train ≤ 2024-06-15, validate 2024-06-16..30. U-Net slot predictions for V2 (ens20 and Da trained on
  ≤ Jun 15) do not exist. The V2 analog therefore uses the V1-fold predictions of ens20, Da and LGBr (trained on
  ≤ May 31), restricted to Jun 16-30. The zoo (base and DRY), the 00 UTC model, the rollout and the gate distance are
  refitted on ≤ Jun 15.
- V1 fold: train ≤ 2024-05-31, validate June. This is exactly the bh-t62-val C19 analog. The run checks that the
  rebuilt C19 analog reproduces its V1 score of 0.497853.
- Reference: the C19 analog of each fold. Reported for every configuration and fold: score, gain, per-variable
  dr, paired day-bootstrap p05 (10 days without replacement, 10,000 draws, seed 0) and 5-day block gains.

## Choice rule (fixed now)

1. Veto: a configuration whose V1 gain is below −0.0005 is vetoed.
2. Among the configurations that are not vetoed, pick the highest V2 gain. Ties within 1e-6 go to the earlier entry
   in this order: add_w3, add_tau20, add_w10, add_tau10, rep_w3, rep_tau20, rep_w10, rep_tau10 (milder first).
3. If every configuration is vetoed, pick the highest V2 gain anyway and flag it "vetoed by V1".
4. C20d is built with the chosen configuration even if its V2 gain is ≤ 0, because per S32 the result is reported but
   does not gate. The flag goes with it.

## Build (Kaggle CPU kernel bh-t66-build)

- C19 is rebuilt from bh-t62-build `t62_members.npz` with the t63 code and checked against C19.zip. The csv sha256 must
  match.
- C19m is rebuilt with the shift code as a check: λ RH −0.2534, V +0.1102, with D from the C19 members. Its csv sha256
  must equal the bh-t63-combo C19m.
- Zoo refit on all training days: base zoo5 a1 (checked against the C19 ZOOA1) and DRY_x for the chosen x.
- C20d: C19 with the chosen zoo change.
- C20dm (= C20d+m): C20d plus the C19m period-mean shift, with the same λ and the same D from the C19 members. RH is
  clipped.
- Sanity checks (columns, ids, row count, finite values, RH in [0, 100]) and sha256 for every zip.
