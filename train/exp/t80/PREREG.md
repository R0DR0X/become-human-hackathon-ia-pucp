# T80 pre-registration: DayNet, a whole-day spatio-temporal net (S38)

Written on 2026-12-02, before any T80 run was trained or scored. Nothing below changes after the scores are seen.

## Why a new family

Every network so far sees one target hour at a time, with GFS lags of at most ±2 h (U-Nets, Da, D; ConvLSTM over the
same short window, L22). The whole-day context failed as handcrafted features (runctx L17-L18, T30) but was never
learned end to end. WRF is a daily cold start at 00 UTC (L21, L54), so one WRF day is one natural sample: the model
can see the whole forcing of the run (and the evening before it) and produce all 24 hours jointly. DayNet keeps the
parts that are known to help (bias base, GroupNorm in the conv branches L120, EMA 0.999 L33, full 17×13 grid with
derived fields T46/T47) and changes the sample, the temporal model and the output.

## Network (`train/exp/t80/daynet.py`, new file; unet.py and t46/dualnet.py are not edited)

Data, bias base, normalisation, static terrain, grid_sample grid and the U-Net `Block` are copied from
`train/exp/t46/dualnet.py` (its unet.py-default path): base = interpolated GFS + per-(hour, cell) mean bias of the
fold's training rows; GFS, derived fields (divergence, vorticity, dew point) and interpolated GFS normalised with the
training rows' mean/std; 7 static terrain channels; 8 zero-initialised learned static maps.

- **Sample = one WRF day D.** 30 GFS frames: D−1 18 UTC … D 23 UTC (the 24 hours of D plus the previous 6 h). A missing
  hour takes the nearest available hour of the same period (train or test, as `lag_index`, ties to the earlier one).
  Targets: the 24 hours of D; hours absent from the data are masked out of the loss and never predicted.
- **Per-frame coarse encoder** (17×13, shared across frames): input 9 ch = 4 GFS + 3 derived + hour-of-day sin/cos;
  conv3×3 → GN → GELU ×2 at width 48 (17×13), then stride-2 conv3×3 → GN → GELU, conv3×3 → GN → GELU at width 96
  (9×7 tokens per frame).
- **Temporal transformer**: learned position embedding per frame (30 × 96); 3 blocks, each = pre-LN multi-head
  self-attention across the 30 frames at every 9×7 position (4 heads, d 96) + pre-LN MLP (96 → 192 → 96, dropout 0.1),
  then a per-frame spatial mix (conv3×3 → GN → GELU, residual) so tokens exchange information across positions.
- **Decoder, per target hour** (frames 7-30 = hours 00-23 of D): the 9×7 token map upsampled to 17×13 (bilinear,
  align_corners: the stride-2 grid shares the corners), concatenated with the frame's 17×13 encoder map, conv3×3 → GN →
  GELU ×2 to 48 channels (Dropout2d 0.1), grid_sample onto 70×35 (dualnet's grid).
- **Fine branch**: the dualnet/unet.py GroupNorm U-Net (`Block`, 3 levels, width 48, Dropout2d 0.1) on
  [decoder map (48), interpolated GFS of that hour (4), bias channel of that hour (4), 7 static, hour sin/cos (2),
  learned static (8)] padded to 72×40; the decoder map is also average-pooled into the bottleneck (as Da's z8); a
  zero-initialised 1×1 head gives the residual (4 variables, in C units).
- **Output** = base + residual × C for all 24 hours of the day jointly (00 UTC from the model; RH clipped at
  prediction).
- **Loss**: MSE of the C-normalised residual, mean over pixels and the 4 variables, weighted per target hour: scored
  hours (00, 03, …, 21 UTC, 00 UTC included: the cold-start frame) ×2, other hours ×1, missing hours 0.
- **Training**: batch = 2 days (48 target hours, comparable to Da's 32-hour batches), 40 epochs over the training days
  (= 40 epochs of hour samples), AdamW lr 1e-3, wd 1e-2, OneCycle (pct 0.15), grad clip 1, input noise 0.05 on every
  GFS input (coarse frames, derived fields, fine GFS), EMA 0.999 readout (validation only logged every 5 epochs, never
  used to choose anything), fixed seeds (`torch.manual_seed`, `np.random.seed`).
- **Sizes chosen for a T4 and ~125 days**: ≈ 4-5 M parameters (exact count in each run json; the U-Net width 48 is
  below Da's 64 because the 24 hours of a day share one coarse context and ~93-123 training days give far fewer
  independent samples than hours). Peak memory per run well under 16 GB; two runs per T4.

## Runs (private Kaggle GPU kernel `bh-t80`, T4 ×2, 2 runs per GPU)

- Validation twins: seeds 0, 1 × {V1, VM} (4 runs, `--light`): `T80N_v1_s{0,1}`, `T80N_vm_s{0,1}`.
- Full-data seeds 0, 1, 2 (`--split full`), `T80N_full_s{0,1,2}`, trained in the same kernel because GPU queue time is
  the bottleneck (T57, T67, T77). **They are used only if the rule below passes**; otherwise they are never read.
- A run with missing or non-finite outputs fails; a failed fold run means no pass.

## Scoring (`t80_eval.py`, private Kaggle CPU kernel `bh-t80-eval`)

Analog = the C20d analog of `train/exp/t78/t78_val.py` (t66_val build on the t62_val inputs: [ens, Da3, zoo, LGBr,
rollout] with t62_val weights19, C17b 00 UTC alphas, U/V distance gate on the U-Net slot; zoo = add_tau10). It must
reproduce bh-t78-val's C20d analog (V1 0.4983326306977176, VM 0.4514645054474772) within 1e-6, and C19 bh-t62-val's.
N = equal-weight float32 mean of the 2 seeds of the fold (RH clipped), as Da3.

- **(a) third**: U-Net slot = (ens + Da3 + N)/3.
- **(b) replace**: U-Net slot = 0.5 ens + 0.5 N (N replaces Da3).
- The gate always acts on the new slot.
- Reported per fold and configuration: score, gain vs the C20d analog, per-variable contribution −dr_v/4 (sums to the
  gain), RH/T gain = RH + T contributions, U/V gain = U + V contributions, paired day-bootstrap p5 (10-day draws, 1e4,
  seed 0), 5-day block gains; the same per single seed.
- Standalone scored-hour scores on the same folds: N (2-seed mean and each seed), Da3, Da2 (the first two reference Da
  runs, T47Da s0/s1: the equal-seed-count comparison), ens.

## Decision (fixed now; V1 decides, VM is reported only, L130)

- **Config** = the one of (a), (b) with the larger V1 RH/T gain (ties → (a), the smaller departure).
- **Promising** if that V1 RH/T gain ≥ **+0.0005**, or N (2-seed mean) standalone V1 score > Da2 standalone V1 score.
- **U/V**: taken from the new slot of the chosen config only if that config's V1 U/V gain > 0; otherwise U/V keep the
  base slot (C20d's), i.e. the candidates change RH/T only.
- Not promising → no build; the full-data runs are not used.

## Build (only if promising; `t80_build.py`, private Kaggle CPU kernel `bh-t80-build`)

From the C19 members (`bh-t62-build` t62_members.npz), DA3 = mean of the 3 `bh-t52-da` full-data Da seeds,
ENS = 2·SLOT − DA3 (as T67/T71/T73), X = mean of the 3 full-data DayNet seeds:
(a) SLOT' = (ENS + DA3 + X)/3, (b) SLOT' = 0.5·ENS + 0.5·X; then SLOT'[U, V] = SLOT[U, V] unless U/V were taken.

- **C25** = C20d with SLOT → SLOT' (dry zoo slot ZN of `bh-t66-build` v2, gate on ZN − SLOT'); clean.
- **C25m** = C20dm with SLOT → SLOT' (C25 + the C19m shift λ RH −0.2534, V +0.1102 with D_v from the C19 members).
- Rebuild checks in the same kernel: C19, C20d and C20dm csv sha256 equal to T62 / T66 (b84a3320…, 16bc8762…,
  fa50f3cb…). Sanity checks (columns, ids, rows, finite, no NaN, RH in [0, 100]), U/V identity vs C20d/C20dm when U/V
  are not taken, csv and zip sha256, mean |Δ| vs C20d / C20dm.
- `--self-test` (smoke kernel): X := the neutral member (SLOT for (a), DA3 for (b)), so C25 = C20d and C25m = C20dm
  within the 3-decimal rounding.

## Smoke (private Kaggle CPU kernel `bh-t80-smoke`, before any GPU run)

`check80.py`: day indexing (every row of each period is exactly one masked-in target; complete days map to 24
consecutive rows; 123 train / 33 test days), unet.py and t46/dualnet.py byte-identical to their committed sha256,
one epoch on 3 V1 days (shapes, finite outputs, json fields) and on 2 full-data days (test outputs and weights), the
eval self-test (`--smoke` zoo groups) and the build self-test.

## Amendment A1 (2026-12-02 ~06:30 UTC, after the bh-t80 runs finished, before any analog scoring)

What was seen: only the standalone validation scores that every run logs (V1 0.4383 / 0.4296, VM 0.3691 / 0.3734;
Da single seeds ≈ 0.465-0.469 V1, ≈ 0.41 VM). The EMA-logged validation curve rises monotonically to the last epoch
(V1 0.306 → 0.438). Diagnosis (mechanical, not architectural): with 2-day batches a run has only 1880 (V1) / 1280 (VM)
/ 2480 (full) optimiser steps, and the EMA 0.999 readout, which starts as a copy of the initial weights, still holds
0.999^steps of them: 15 % on V1, 28 % on VM, 8 % on full (zero-initialised head → the residual is shrunk toward the
bias base). Da / unet.py take ~2760 steps on V1 (6 %).

Change: **version N1 = batch of 1 day** (24 target hours per step, Da uses 32), everything else identical (sizes, 40
epochs, lr, OneCycle, EMA 0.999, noise, loss weights, seeds). Steps: V1 3720 (2.4 % EMA init weight), VM 2560 (7.7 %),
full 4920 (0.7 %). Runs `T80N1_{v1,vm}_s{0,1}` and `T80N1_full_s{0,1,2}` in kernel `bh-t80-n1`, scored by
`bh-t80-eval-n1` with the same analog, configurations and rule.

- Version N (the original pre-registration) is still scored (`bh-t80-eval`) and reported under its own rule.
- The candidate is built from N1 if N1 is promising under the rule; from N only if N is promising and N1 is not;
  if both are promising, the one with the larger V1 RH/T gain of its chosen config.
- No other change; no further amendment will be made from these numbers.

## Amendment A2 (parent instruction S40; written 2026-12-02 ~06:45 UTC, while bh-t80-n1 was still training, before any N1 number was seen and before any analog scoring of N1)

**Gate "clearly superior"** (N1 only): with standalone scored-hour scores on each fold,
Da_V1 = mean of the standalone scores of the 3 single reference Da runs (T47Da s0, s1, T51Da s2) and
N1_V1 = mean of the standalone scores of the 2 single N1 runs (per-seed averages: equal footing, ≈ 0.467 for Da):
**N1_V1 ≥ Da_V1 + 0.005 and N1_VM ≥ Da_VM − 0.005.** The 2-seed-mean N1 vs Da2 is reported for information.
"U/V clearly better": the standalone U/V part s_UV = −(r_U/C_U + r_V/C_V)/4 (per-seed average) on V1, N1 ≥ Da + 0.0025.

**If N1 is clearly superior** (replaces the A1/PREREG decision for N1):
- Two variants of the C20d stack with the net slot S: **(i)** S = N (N replaces ens20 and Da3), **(ii)** S = (ens + Da3 +
  N)/3. Everything else as C20d: zoo a1 + dry member (add_tau10), rollout, LGBr, 00 UTC model with the C17b alphas,
  U/V distance gate on the slot.
- **RH/T weights refitted on V1 with the T76 method** (`train/exp/t76/t76_lib.py`, imported unchanged): members
  [S, zoo, LGBr, R], per variable non-negative weights summing to 1, J = SSE/SSE(w0) + λ‖w − w0‖², prior w0 = the C20d
  weights with the slot weight = ens + Da weight (RH 0.4675, 0.3825, 0, 0.15; T 0.34, 0.3825, 0.1275, 0.15), exact
  convex solve (RH/T have no gate), λ grid {0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, ∞} chosen by leave-one-block-out
  over the 6 V1 5-day blocks (ties → larger λ), final W* fitted on all of V1; **the honest estimate is the nested LOBO
  V1 gain** (outer block held out, inner LOBO picks λ).
- **U/V**: weights kept as in C20d. If N1's U/V is clearly better (above), U/V weights are refitted with the same method
  (generalised gate on S, SLSQP as T76). The U/V slot is the variant's S only if U/V are clearly better or the variant's
  V1 U/V gain at the C20d weights is > 0; otherwise U/V keep the base C20d slot (U/V bit-identical to C20d).
- Reported for both variants: C20d-analog gains per variable at the C20d weights, LOBO λ, W*, nested-LOBO and in-sample
  V1 gains per variable, VM gains of W* (information only), p5 and blocks.
- **Build** C25 (on C20d) and C25m (+ the C19m shift) for the variant with the larger nested-LOBO V1 gain (ties → (ii));
  test assembly = the T76 generic assembly on [S_test, ZN, LGBR, AR] with W*, the C19 00 UTC model and alphas
  (it must reproduce C20d within 0.002 at w0 with S = SLOT), U/V as above; S_test from the 3 full-data N1 seeds
  (variant (ii): (ENS + DA3 + N3)/3). Rebuild checks and sanity checks as in the PREREG build.

**If N1 is not clearly superior**: the original PREREG rule (with A1) applies unchanged.
