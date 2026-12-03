# T92 pre-registration: L1 → MSE W64 U-Nets for the ens20 half of the slot (S41, S42)

Written on 2026-12-03, before any T92 run was trained or scored. Nothing below changes after the scores are seen.

## Why

- L146/L147 (T90): L1 for 30 epochs then MSE for 10 on Da was positive on both folds in the C26 analog (V1 +0.00047,
  RH+T +0.00038, every V1 seed positive on RH+T; VM +0.00049) and moved the public board as predicted: C28l 0.51504
  (+0.00035 vs C26), C28lm2 0.51571 (+0.00039 vs C26m2).
- The other half of the U-Net slot is still ens20 (L16), trained with plain MSE by `train/exp/unet.py` (L32). T92 asks
  whether the same two-stage loss helps the U-Net family too.
- L130: the public board follows V1 for RH/T, not for U/V. So RH+T is judged on V1, and wind is only taken from the
  variant if it does not get worse on V1 nor on VM.
- L101/L126: one seed against another moves an analog by about ±0.0005, so every L1→MSE run is paired with a plain
  W64 retrained under the same seed in the same kernel. The comparison then isolates the loss.

## Network (fixed now)

`train/exp/t92/unet92.py` copies `train/exp/unet.py`, which is not edited. The copy adds one opt-in option,
`--l1-epochs N`. Without it (or with `--l1-epochs 0`) the script behaves as `unet.py` byte for byte: same val and test
outputs, same json except the timing. `check92.py` proves it on a private Kaggle CPU kernel.

Every run uses the plain F64 member of ens20 (models/manifest.json `F64_s0..4`):

- `--lags=-2,-1,0,1,2 --target bias --width 64 --epochs 35`;
- lr 2e-3 with OneCycle (pct 0.15), AdamW wd 1e-2;
- batch 32, dropout 0.1, input noise 0.05, gradient clip 1;
- readout = EMA 0.999; every other unet.py option at its default.

Two configurations:

| Config | Flags | Loss |
|---|---|---|
| `P` (paired reference) | none | MSE for all 35 epochs (= unet.py) |
| `UL` (the item) | `--l1-epochs 26` | L1 for epochs 1-26, MSE for 27-35 |

26 = round(3/4 × 35) (35 epochs × 3/4 = 26.25). The L1 stage uses the same per-variable weighted mean as the MSE: the
batch mean, over the 4 variables, of the per-row mean |prediction − target| over the pixels of the C-normalised
residual. Nothing else changes: the OneCycle schedule spans all 35 epochs, the EMA runs throughout, and the readout is
the final EMA.

## Runs (private Kaggle GPU kernel `bh-t92`, T4 ×2, 4 parallel workers)

{V1, VM} × {P, UL} × seeds {0, 1, 2} = 12 runs, all `--light` (validation only).

- V1 trains up to May 31 and validates June.
- VM trains up to Apr 30 and validates May.

If a GPU kernel waits in the queue for more than 3 hours, T92 stops and reports.

## Evaluation (private Kaggle CPU kernel `bh-t92-eval`, `t92_eval.py`)

### The C28l analog

It is the T90 C26 analog (`train/exp/t90/t90_eval.py`) with the Da half of the slot set to the 3-seed mean of the
T90 L1 → MSE Da runs (`T90L1_{v1,vm}_s{0,1,2}`, kernel output bh-t90, sha256-checked):

- members [ens20, Da, zoo add_tau10, LGBr, rollout] with weights19 and the C17b alphas for T/U/V;
- at 00 UTC RH the rh_phys 00 UTC model, the zoo weight moved to the slot, α_RH = 0.7049391116252829;
- the rollout re-run from the rh_phys 00 UTC frame;
- the U/V distance gate on the slot (0.5 · ens half + 0.5 · Da half), recomputed with the members under test;
- zoo, 00 UTC models, rollout and gate distance refitted per fold.

T92 replaces the ens20 half of the slot by

  **ENSx = 0.5 · ens20 + 0.5 · mean3(cfg)**, cfg ∈ {UL, P},

where ens20 is the fold's ens20 analog (15 V1 / 6 VM validation members, as in T90) and mean3 is the float32 mean of
the cfg's 3 seeds; RH is clipped to [0, 100]. Everything else is unchanged.

### Reference checks (within 1e-6)

| Analog | V1 | VM |
|---|---|---|
| C26 (T47/T51 Da3) | 0.49878281981442474 | 0.4513530248540273 |
| C28l (T90 L1 Da) | 0.49934343378488755 | 0.4517243400987019 |

### Reported per fold

- score and gain of the UL construction vs the P construction;
- the gain per variable (−Δr_v/4), RH+T and U+V;
- the paired day-bootstrap p5 (10-day draws, 10⁴, seed 0) and the 5-day block gains;
- per-seed paired gains (seed k of UL vs seed k of P, each in 0.5 · ens20 + 0.5 · that seed);
- standalone scores of UL and P (seed and 3-seed mean);
- the RH/T-only mix (UL for RH/T, P for U/V in the ens half);
- information only: P vs the plain C28l analog, and UL vs the plain C28l analog.

## Decision (fixed now)

- **take_UV** if gain_UV(V1) ≥ 0 **and** gain_UV(VM) ≥ 0.
- **pass** if all three hold:
  - gain_RHT(V1) ≥ **+0.0003**;
  - gain(VM), all variables, ≥ **−0.0015**;
  - the VM gain of the variant that would be built is ≥ −0.0015. That variant uses all variables if take_UV holds, and
    is the RH/T-only mix otherwise.
- Everything is a 3-seed mean in the C28l analog, UL construction vs P construction.
- The decision ignores p5, the blocks, the per-seed numbers, the standalone scores and the info lines. They are only
  reported.

## If UL passes

**Full-data seeds.** Private Kaggle GPU kernel `bh-t92-full` trains 6 full-data UL seeds (0-5): `--split full`, the
same flags. If it waits in the queue for more than 3 hours, T92 stops and reports.

**Build.** Private Kaggle CPU kernel `bh-t92-build` (`t92_build.py`, a copy of `t90_build.py`):

- **Rebuild checks** (csv sha256): C20d 16bc8762…, C26 3ef9a888…, C26m2 f806af19…, and
  C28l 53b205f4…, C28lm2 04e32fd8… (as `t90_build.py --items L1:item`).
- **C29u.** C28l with the ens20 half of the slot replaced:
  - DA3 = the mean of the 3 T52 Da seeds, and ENS = 2·SLOT − DA3 (the ens20 test mean);
  - DAL = the mean of the 3 T90 full-data L1 Da seeds (the Da half of C28l);
  - UL6 = the mean of the 6 full-data UL seeds (scored test rows), with its U/V channels set to ENS when take_UV does
    not hold;
  - SLOTu = 0.5 · (0.5 · ENS + 0.5 · UL6) + 0.5 · DAL.

  Everything else is as in C28l / C26, and the gate acts on the new slot.
- **C29um2.** C29u + the C26m2 shift: RH −0.2534·D_RH at 03-21 UTC only, V +0.1102·D_V, D from the C19 members. Rounded
  to 3 decimals, RH clipped.
- **Checks.** Sanity (columns, ids, rows, finite, no NaN, RH in [0, 100]), csv and zip sha256, and mean |Δ| vs C28l
  and C28lm2.
- **Self-test** (smoke kernel): UL6 = ENS, so C29u must equal C28l and C29um2 must equal C28lm2 (max |Δ| ≤ 0.0011).

Nothing is ever submitted. The parent decides.
