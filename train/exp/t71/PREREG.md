# T71 pre-registration: hour-head dual-grid net D in the C19 slot (S35)

Written 2026-12-01, before any T71 run was trained or scored. Nothing below changes after the scores are seen. Per S32
the analog numbers are reported, not gating: C22 and C22dm are built whatever the gains are. This file only fixes WHICH
slot change goes into the build.

## The net D

`train/exp/t46/dualnet.py` in its default mode (T46): 7 zero-initialised hour heads (03..21 UTC), 00/01 UTC out of the
loss, 00 UTC output = GFS + 00 UTC bias, W64, lags −2..+2, 40 epochs, lr 1e-3, EMA 0.999. The file is shipped to Kaggle
byte for byte (sha256 21fbdd4a…) and never edited. No flags besides `--name --split --seed --out [--light]`.

D3 = 3 seeds per fold:

| Fold | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| V1 | T46D_v1_s0 (T46, Colab) | T46D_v1_s1 (T46, Colab) | T71D_v1_s2 (Kaggle GPU, bh-t71-d) |
| VM | T46D_vm_s0 (T46, Colab) | T46D_vm_s1 (T46, Colab) | T71D_vm_s2 (Kaggle GPU, bh-t71-d) |
| full | T71D_full_s0 | T71D_full_s1 | T71D_full_s2 (all Kaggle GPU, bh-t71-d, `--split full`) |

The 4 T46 validation files are relayed byte for byte into the private dataset `bh-t71-dval` (sha256 checked in the kernel).

## Scoring (`t71_eval.py`, private Kaggle CPU kernel `bh-t71-eval`)

- **Reference: the C19 analog**, as `train/exp/t67/t67_eval.py` (= `train/exp/t62/t62_val.py` "C19"): [ens, Da, zoo5 a1,
  LGBr, R], rollout weights RH/T 0.15, U 0, V 0.10, C17b 00 UTC alphas, U/V distance gate (κ 0.12, d0 1.5) on the U-Net
  slot 0.5 ens + 0.5 Da. Da = Da3 (bh-t58-da, sha256-checked). It must reproduce bh-t62-val (V1 0.497853, VM 0.451038)
  within 1e-6 (L94 numbers: the C19 analog).
- Each candidate changes only the Da member of the slot (the gate acts on the new slot):
  - **(a)** Y = mean(Da3, D3) = the equal-weight float32 mean of the 3 Da runs and the 3 D runs (RH clipped).
  - **(b)** Y = D3 = the equal-weight float32 mean of the 3 D runs (RH clipped).
- Reported per candidate and fold: score, gain vs the C19 analog, per-variable dr, paired day-bootstrap p5 (10-day
  draws, 1e4, seed 0), 5-day block gains, and the L94 verdict for information.

## Choice for the build (fixed now)

- A candidate is **vetoed** if its VM gain is < −0.0015.
- The choice is the non-vetoed candidate with the **larger V1 gain** (ties → (a)).
- If both are vetoed: (a), the smaller departure from C19 (reported as such).

## Builds (private Kaggle CPU kernel `bh-t71-build`)

- ENS = 2·SLOT − DA3 from the C19 members (`bh-t62-build` t62_members.npz, DA3 = mean of the 3 `bh-t52-da` seeds), as
  T67. X = mean of the 3 Da + 3 D full-data runs for (a), mean of the 3 D runs for (b). SLOT' = 0.5 ENS + 0.5 X.
- **C22** = C19 with SLOT → SLOT' (assembly and gate otherwise unchanged).
- **C22dm** = C20dm with SLOT → SLOT': zoo slot at 03–21 UTC = ZN (the add_tau10 dry member, `bh-t66-build` v2
  t66_zoo.npz), gate on ZN − SLOT', then the C19m shift (λ RH −0.2534, V +0.1102) with D_v from the C19 members, as
  `t66_build.shifted` (rounded to 3 decimals, RH clipped).
- In the same kernel: C19 rebuilt and checked against `train/exp/t62/out/bh-t62-build/out/C19.zip` (csv sha256
  b84a3320…), C20dm rebuilt and checked against `train/exp/t66/out/bh-t66-build-add_tau10/out/C20dm.zip` (csv sha256
  fa50f3cb…). Sanity checks (columns, ids, rows, finite, RH in [0, 100]) and sha256 of every zip.

## Diagnostics only (never used to choose)

- Per seed: (a_s) Y = mean(Da3 runs + D seed s), (b_s) Y = D seed s alone; 2-seed T46-only versions (a2, b2).
- Plain scored-hour scores of every D run and of D3.
