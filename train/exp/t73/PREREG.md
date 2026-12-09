# T73 pre-registration: norm-free starter-lineage net S and Da-NF in the C19 slot (S36)

Written 2026-12-01, before any T73 run was trained or scored. Nothing below changes after the scores are seen.

## Nets

**Family S** (`snet.py`, our own code, re-implemented from the architecture description of the public notebook
"intento 1 renzo rettis" (T72, L119); no code copied from it):

- Coarse encoder on the 17×13 GFS: [normalised GFS lags −2..+2 (20 ch), hour sin/cos (2 ch)] → conv3×3 → GELU →
  conv3×3 → GELU (width w), then `grid_sample` (align_corners, the unet.py / dualnet.py grid) onto the 70×35 WRF grid.
- Concatenated at 70×35 with: the interpolated GFS lags −2..+2 (20 ch, normalised as unet.py), DEM (z-score) and its
  two slopes (np.gradient, each / its std) (3 ch), a learned static map (8 ch, zero-initialised parameter), hour
  sin/cos (2 ch).
- Stem conv3×3 → width w; residual blocks `x + conv3×3(drop(GELU(conv3×3_dil(GELU(x)))))` (Dropout2d 0.1);
  GELU → zero-initialised 1×1 head (4 outputs). No normalisation layer anywhere.
- Variants: **S64** (w 64, dilations 1, 2, 4, 1), **S96** (w 96, dilations 1, 2, 4, 1), **S6** (w 64, dilations
  1, 2, 4, 8, 2, 1).
- Trained on OUR target and settings: target (Y − (GFS + per-(hour, cell) bias)) / C (the unet.py / Da bias base,
  bias from the fold's training rows), MSE over the 4 normalised variables, one head for all hours, every training
  hour in the loss (00/01 UTC included, as Da), 00 UTC prediction from the model; AdamW lr 1e-3, wd 1e-2, OneCycle
  (pct 0.15), batch 32, 40 epochs, grad clip 1, input noise 0.05 on the GFS inputs, EMA 0.999 readout (all as Da).
  Validation is only logged, never used to pick an epoch.

**Da-NF** (`dualnet_nf.py`): a copy of `train/exp/t46/dualnet.py` in which every `nn.GroupNorm` (the U-Net fine branch
`Block` and the coarse encoder) is `nn.Identity()`; nothing else changes. Run with `--single-head` (= Da, T47).

## Runs

- Validation twins: seeds 0 and 1 on V1 and on VM for each of S64, S96, S6, Da-NF (16 runs), one private Kaggle GPU
  kernel `bh-t73-gpu` (T4×2, several processes). Names `T73<V>_<fold>_s<seed>`, V ∈ {S64, S96, S6, DaNF}.
- A run whose outputs are missing or non-finite counts as failed; a variant with a failed run fails.

## Scoring (`t73_eval.py`, private Kaggle CPU kernel `bh-t73-eval`)

- **Reference: the C19 analog** of `train/exp/t71/t71_eval.py` (= t62_val "C19"): [ens, Da3, zoo5 a1, LGBr, R],
  rollout RH/T 0.15, U 0, V 0.10, C17b 00 UTC alphas, U/V distance gate (κ 0.12, d0 1.5) on the U-Net slot. Must
  reproduce bh-t62-val (V1 0.497853, VM 0.451038) within 1e-6. ens = the ens20 validation analog (15 V1 / 6 VM U-Nets),
  Da3 = the 3 Da runs of bh-t58-da.
- Member of a variant = equal-weight float32 mean of its 2 seeds (RH clipped), as Da3.
- Configurations (the gate always acts on the new slot):
  - **(i) third** (S variants): slot = (ens + Da3 + S)/3.
  - **(ii) replace** (S variants): slot = 0.5·S + 0.5·Da3 (S replaces ens20).
  - **(nf)** (Da-NF): slot = 0.5·ens + 0.5·DaNF (Da-NF replaces Da3).
- Reported per configuration and fold: gain vs the C19 analog, per-variable dr, paired day-bootstrap p5 (10-day draws,
  1e4, seed 0), 5-day block gains, L94 verdict for information.

## Pass rule and choice (fixed now)

- A configuration **passes** if its V1 gain ≥ **+0.001** and its VM gain ≥ **−0.0015**.
- A variant passes if at least one of its configurations passes. Its build configuration is the passing one with the
  larger V1 gain (ties → (i), the smaller departure from C19).
- Every passing variant (zero, one or several) gets 3 full-data seeds (0, 1, 2; `--split full`) on Kaggle GPU
  (`bh-t73-full`) and a candidate **C23_<V>dm** built on Kaggle CPU (`bh-t73-build`). No variant passes → nothing is
  trained or built beyond step 2.

## Build (only for passing variants)

- From the C19 members (`bh-t62-build` t62_members.npz), DA3 = mean of the 3 `bh-t52-da` full-data Da seeds,
  ENS = 2·SLOT − DA3 (as T67/T71). X = mean of the 3 full-data seeds of the variant.
  - (i): SLOT' = (ENS + DA3 + X)/3; (ii): SLOT' = 0.5·X + 0.5·DA3; (nf): SLOT' = 0.5·ENS + 0.5·X.
- **C23_<V>dm** = C20dm with SLOT → SLOT' (dry zoo slot ZN of `bh-t66-build` v2, gate on ZN − SLOT', then the C19m
  shift λ RH −0.2534, V +0.1102 with D_v from the C19 members; 3-decimal rounding, RH clipped), as T71's C22dm.
- Same kernel: C19 and C20dm rebuilt and checked by csv sha256 against T62 / T66 (b84a3320…, fa50f3cb…); sanity checks
  (columns, ids, rows, finite, RH in [0, 100]) and sha256 of every zip.

## Diagnostics only (never used to choose)

- Per-seed versions of every configuration; plain scored-hour scores of every run and of each 2-seed mean; Da2 control
  (the first 2 Da seeds replacing Da3) to read Da-NF at an equal seed count.
