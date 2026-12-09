# T65 pre-registration: rollout v2 inside C19 (S32)

Written on 2026-12-01, before any T65 scoring. Nothing below is chosen from a T65 number. The settings come from
the task line (T61 option 4) and from conventions already in the repo (the zoo's hour-local and recency weights,
`train/exp/t29/zoo.py`). The validation numbers are reported for information only and do not gate the build (S32).

## Rollout v2 member R2

R2 keeps the T54/T58 rollout (`train/exp/t58/t54_lib.py`, `t58_lib.ar_member`) and changes only three things:

- **Basis.** Per-variable pixel-centred PCA of the fold's training WRF fields, coordinates divided by C_v (as T54).
  The state is the top **k** components per variable, with k ∈ {75, 150}. GFS features stay as in T54: the
  interpolated GFS projected on the top 25 components of each variable, at lags h−1, h, h+1, plus the hour one-hot.
  These features are the same for both k.
- **Fit: hour-local with tau30 recency, instead of one pooled fit.** The target is the increment z_h − z_{h−1} on the
  same-day training transitions, as in T54. For each target hour h = 1..23 there is a separate weighted ridge over all
  transitions, with:
  - weight w = exp(−0.5 (Δh / 2)²) · exp(−age / 30);
  - Δh = |h' − h|, the non-circular distance to the transition's target hour h' (transitions never cross 23 → 00 UTC);
  - age = the days from the transition's target time to the last fitting time (`zoo.Context.tsd`, as zoo.member).

  The rest is the zoo's ridge (`zoo.member`), not the T54 `fit_ar`:
  - rows with w < 1e-4 · max w are dropped;
  - features are standardised with the weighted mean and sd (+1e-6);
  - the intercept is weighted and unpenalised;
  - the penalty is λ · Σw · I, solved in float64.

  The step to hour h uses the model fitted for h.
- **Bagging instead of the inner λ choice.** λ ∈ {0.03, 0.1, 0.3} × k ∈ {75, 150} give 6 rollouts. R2 is the float64
  mean of their 6 back-projected fields, then RH is clipped to [0, 100]. There is no λ selection on the last 14
  training days.

The rollout itself is unchanged:
- each day starts from the projection (in each basis k) of the fold's 00 UTC model at 00 UTC;
- it steps hourly to 23 UTC;
- a missing hour reuses the GFS of the nearest row of the same day;
- scored rows without a rollout state take zoo5, as T58/C19 do (the count is reported).

For the test period ("full"), the basis and the fits use all training rows. The initial state is the C19 00 UTC
model prediction H0 stored in `t62_members.npz`.

## Candidates (test period, private Kaggle CPU kernel `bh-t65-build`)

- **C20r** = C19 with the rollout member R replaced by R2. Everything else is unchanged:
  - members SLOT (0.5 ens20 + 0.5 mean Da), ZOOA1, LGBR and H0 from `t62_members.npz` (kernel output `bh-t62-build`);
  - the C17b coefficients with the same rollout slot weights, RH 0.15, T 0.15, U 0, V 0.10
    (`t62_build.rollout_coef`, W_R19);
  - the same U/V distance gate (κ 0.12, d0 1.5, stored d_test).

  The assembly is `train/exp/t63/t63_build.rebuild_c19` with the AR member swapped.
- **C20r+m** = C20r + λ_RH·D_RH + λ_V·D_V, with λ_RH = −0.2534 and λ_V = +0.1102 (the C19m λ, L110; T and U get 0).
  - D_v = the test-period mean of (ZOOA1 − SLOT) per scored hour × pixel. These are the C19 members, so D is the same
    D as T63/C19m.
  - It is applied to the C20r CSV values, rounded to 3 decimals, and then RH is clipped. This is T63's `emit`.

## Checks in the build kernel

1. C19 rebuilt from `t62_members.npz` is byte-identical to the C19.csv inside `C19.zip`
   (csv sha256 b84a3320…, zip sha256 9852fa6e…).
2. The T58 rollout R, recomputed on the test period in this kernel (`t58_lib.ar_member`, initial state = stored H0),
   matches the stored AR. The max |Δ| is reported. C19 rebuilt with the recomputed R is compared with C19.zip (max |Δ|).
3. C19m rebuilt here (C19 + the λ above, same D and emit) is byte-identical to T63's C19m csv (sha256 509989b3…).
4. For C20r and C20r+m: columns, ids and row count = sample_submission.csv, every value finite, no NaN, and
   RH in [0, 100]. Each gets sha256 for the csv and the zip, plus the mean |Δ| vs C19 (and vs C19m for C20r+m).

## Validation analog (private Kaggle CPU kernel `bh-t65-val`; information only, S32)

The C19 analog of `train/exp/t62/t62_val.py` has the members ens, Da, zoo5 a1, LGBr, R and h00, the noU weights
and the gate. The **C20r analog** is the same with R2 in place of R. Both are reported on V1 and VM:
- the gain vs the C19 analog;
- the per-variable Δr;
- the paired day-bootstrap p5 (10 of the days, 10,000 draws, seed 0);
- the 5-day block gains;
- the L94 verdict: V1 ≥ +0.0015, p5 > 0, ≥ 5 of 6 V1 blocks positive, VM ≥ −0.0015.

Diagnostics only. None of them changes the candidate:
- R alone and R2 alone;
- each of the 6 bag components alone, and inside the C19 analog;
- two ablations of R2, both with the same bag:
  - "tau30": one pooled fit with recency weights only;
  - "hl": hour kernel only, no recency;
- day-mean error correlation of R2 and of R vs the C19 analog;
- the checks:
  - C19 − C18r analog vs T62 (V1 +0.00057, VM +0.00106) within 5e-5;
  - R alone vs T54 (V1 0.40670, VM 0.35331) within 1e-4.

Nothing is submitted by T65; the parent submits.
