# T90 pre-registration: C-Mixup Da and two-stage-loss Da on the C26 base (S41, S42)

Written on 2026-12-03, before any T90 run was trained or scored. Nothing below changes after the scores are seen.

## Why

- L137 (T82, lever 4): C-Mixup (Yao et al. 2022, arXiv 2210.05775) mixes only samples whose labels are similar, which
  keeps mixup's regularisation without creating implausible targets. It is untried on Da.
- L138 (Sonnet, LEAP 7th place): train with L1 first, then finish with MSE. L1 is robust to outlier frames early on,
  and the MSE stage aligns the final weights with the RMSE metric.
- L139/L141: C26 is the current clean base (public 0.51469), and C26m2 is the best public candidate (0.51532).
- L130: the public board follows V1 for RH/T but not for U/V. So RH/T are judged on V1, and wind must not get worse on
  V1 or VM.
- L101/L126: one Da seed against another moves the C20d analog by about ±0.0005. That is why each item is paired with
  a plain-Da retrain that uses the same seeds in the same kernel.

## Network (fixed now)

`train/exp/t90/dualnet90.py` copies `train/exp/t87/dualnet87.py`, which copies `t77/dualnet77.py`, which copies
`train/exp/t46/dualnet.py`. None of these sources is edited. The copy adds two opt-in options. Without them, the script
behaves as `dualnet.py` byte for byte (check90.py proves it).

Every run uses the Da settings of T47/T52:

- `--single-head`, W64, lags −2..+2, all 24 hours in the loss;
- 40 epochs, AdamW lr 1e-3 with OneCycle (pct 0.15), wd 1e-2;
- batch 32, dropout 0.1, input noise 0.05, gradient clip 1;
- readout = EMA 0.999.

Seeds are 0, 1 and 2.

### Item (a): C-Mixup alone (`CM`: `--cmix 0.5 --cmix-bw 0.5 --cmix-alpha 0.2`)

- **Mixing rate.** Every batch row is mixed with probability 0.5. The other rows stay as they are.
- **Partner pool.** The partner is drawn among the fold's loss rows that have the **same UTC hour**. The row itself is
  excluded.
- **Partner probability.** It is proportional to exp(−|k_i − k_j|² / (2·0.5²)).
  - k is a 2-vector: (domain-mean WRF RH, domain-mean WRF T) of the row's own frame.
  - Each component is standardised per UTC hour, with the mean and sd of that hour's loss rows.
  - The bandwidth is fixed at **0.5 sd**, chosen before any run. With ~93 V1 rows (~63 VM rows) per hour, this keeps
    tens of effective partners near the centre of the key cloud and few in its tails.
- **λ ~ Beta(0.2, 0.2)**, drawn per mixed row.
- **What is mixed.** Mixed row = λ·row_i + (1 − λ)·row_j for:
  - the normalised GFS lag tensors of the fine branch (70×35);
  - the normalised GFS lag tensors of the coarse/dual branches (17×13);
  - the normalised derived coarse fields (divergence, vorticity, dew point);
  - the residual target (Y − base)/C.

  The per-(hour, cell) bias channel, the static fields and the hour harmonics are identical for same-hour pairs, so
  they are not mixed. Input noise is added after the mix, as for unmixed rows. Mixed rows weigh the same in the loss.
- **The 00 UTC cold start.** Partners always share the UTC hour. So a 00 UTC cold-start frame is only ever mixed with
  another 00 UTC cold-start frame, and never with a spun-up frame. Both lag windows of a pair straddle midnight in the
  same way. The similarity key is the frame itself, not a window that crosses 00 UTC. No mix crosses the cold start.
- **RNG.** Mask, partner and λ draws come from their own numpy RandomState(seed + 9000). The batch order still comes
  from the global numpy RNG, as in plain Da.
- **Unchanged.** Normalisation, the bias base, the schedule and the readout are those of plain Da.

The json records the mixed share, the mean λ, and the hour-mismatch and self-partner counts, which must both be 0.

### Item (b): two-stage loss (`L1`: `--l1-epochs 30`)

- Epochs 1-30 use the L1 loss: the mean over the batch and the 4 variables of the per-row mean |prediction − target|
  over the pixels.
- Epochs 31-40 use the default MSE.
- Nothing else changes: OneCycle over all 40 epochs, EMA 0.999 throughout, readout = the final EMA.

## Runs (private Kaggle GPU kernel `bh-t90`, T4 ×2, 4 parallel workers)

The kernel runs {V1, VM} × {DA (plain Da), CM, L1} × seeds {0, 1, 2}, which is 18 runs, all `--light` (validation
only).

- V1 trains up to May 31 and validates June.
- VM trains up to Apr 30 and validates May.

The paired reference is the plain-Da retrain of the same kernel and seeds (DA). If the GPU kernel waits in the queue for
more than 3 hours, T90 stops and reports.

## Evaluation (private Kaggle CPU kernel `bh-t90-eval`, `t90_eval.py`)

### The C26 analog

The C26 analog is `train/exp/t83/t83_val.py` item 1:

- the members are [ens20, Da, zoo add_tau10, LGBr, rollout] with weights19 and the C17b alphas for T/U/V;
- at 00 UTC RH:
  - the 00 UTC model is the rh_phys model;
  - the zoo weight moves to the U-Net slot, half to ens20 and half to Da;
  - α_RH = **0.7049391116252829** (the shipped α_build of C26), fixed on both folds and not refitted per variant;
- the rollout is re-run from the rh_phys 00 UTC frame;
- the U/V distance gate acts on the slot 0.5 ens20 + 0.5 Da, recomputed with the Da under test;
- the zoo, the 00 UTC models, the rollout and the gate distance are refitted per fold.

### Reference checks

These use the T47/T51 Da3 and must hold within 1e-6:

| Analog | V1 | VM |
|---|---|---|
| C20d | 0.4983326306977176 | 0.4514645054474772 |
| C26 (α_build) | 0.49878281981442474 | 0.4513530248540273 |

### Members

The Da half of the slot is the float32 3-seed mean of the kernel's runs of a configuration, with RH clipped. The
reference is DA, the plain-Da 3-seed mean from the same kernel.

### Reported per item and fold

- score and gain vs DA;
- the gain per variable, −Δr_v/4 with r_v = RMSE_v/C_v;
- RH+T and U+V;
- the paired day-bootstrap p5 (10-day draws, 10⁴, seed 0) and the 5-day block gains;
- per-seed paired gains (seed k of the item vs seed k of DA);
- standalone scores;
- the RH/T-only mix (item RH/T with DA U/V).

## Decision (fixed now; each item gets its own verdict)

- **take_UV** if gain_UV(V1) ≥ 0 **and** gain_UV(VM) ≥ 0.
- **pass** if all three hold:
  - gain_RHT(V1) ≥ **+0.0004**;
  - gain(VM), all variables, ≥ **−0.0015**;
  - the VM gain of the variant that would be built is ≥ −0.0015. That variant uses all variables if take_UV holds, and
    is the RH/T-only mix otherwise.
- Everything is a 3-seed mean in the C26 analog vs the paired plain Da.
- The decision ignores p5, the blocks, the per-seed numbers and the standalone scores. They are only reported.

## If an item passes

**Full-data seeds.** Private Kaggle GPU kernel `bh-t90-full` trains 3 full-data seeds (0-2) of the item:
`--split full`, the same flags.

**Build.** Private Kaggle CPU kernel `bh-t90-build` (`t90_build.py`):

- **Rebuild checks.**
  - C20d must have csv sha256 16bc8762….
  - C26 must have csv sha256 3ef9a888….
  - C26m2 must have csv sha256 f806af19….
  - C26 is rebuilt as in `t83_build.py`: rh_phys 00 UTC model, rollout re-run (the rh_phys=False re-run must match the
    stored AR), α_RH 0.7049.
- **C28x.** C26 with the Da half of the U-Net slot replaced:
  - DA3 = the mean of the 3 T52 Da seeds, and ENS = 2·SLOT − DA3;
  - DAx = the mean of the item's 3 full-data seeds, with its U/V channels set to DA3 when take_UV does not hold;
  - SLOTx = 0.5·ENS + 0.5·DAx.

  Everything else is as in C26, and the gate acts on the new slot.
- **C28xm2.** C28x + the C26m2 shift: RH −0.2534·D_RH at 03-21 UTC only, V +0.1102·D_V, with D from the C19 members.
  Rounded to 3 decimals, RH clipped.
- **Names.**

  | Item | On C26 | On C26m2 |
  |---|---|---|
  | (a) C-Mixup | C28m | C28mm2 |
  | (b) two-stage loss | C28l | C28lm2 |

- **Checks.** Sanity (columns, ids, rows, finite, no NaN, RH in [0, 100]), csv and zip sha256, and mean |Δ| vs C26 and
  C26m2.
- **Self-test** (smoke kernel): DAx = DA3, so C28x must equal C26 and C28xm2 must equal C26m2 within the 3-decimal
  rounding.

Nothing is ever submitted. The parent decides.

## Amendment A1 (2026-12-03, after bh-t90-eval; a parent decision, recorded by the parent in the Log)

The pre-registered bar is **waived for item (b) L1 → MSE only**. Its evidence:

- V1 RH+T is +0.00038, against the +0.0004 bar;
- it is positive on both folds (V1 +0.00047, VM +0.00049);
- all 3 V1 seeds are positive on RH+T;
- U+V does not get worse on V1 (+0.00009) nor on VM (+0.00034).

This is a deviation from the rule above, not a pass under it. Item (a) C-Mixup stays rejected. The parent also accepts
this file's reading of "never across the 00 UTC cold start": 00 UTC frames only mix with 00 UTC frames.

Consequences:

- `bh-t90-full` trains 3 full-data L1 seeds.
- `bh-t90-build` builds C28l (on C26) and C28lm2 (on C26m2) with `--items L1:item`. Because take_UV holds, U/V come
  from the variant.
- The C20d, C26 and C26m2 csv sha256 rebuild checks and the sanity checks stay as written above.
