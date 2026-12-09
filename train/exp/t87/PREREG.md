# T87 pre-registration: Da fine-tuned on the latest days (S41, S42)

Written on 2026-12-02, before any T87 run was trained or scored. Nothing below changes after the scores are seen.

## Why

L126 (T77 side finding): Da trained through Jun 15 scores 0.49478 alone on Jun 16-30, against 0.46501 for the Da trained
through May 31. In the C20d analog that is 0.50583 against 0.49814. The most recent days help Da far more than
reweighting the days it already has. L138 (Sonnet, Enefit 1st place): a short fine-tune on the latest days at a reduced
learning rate. The full-data Da members (bh-t52-da, in C18a … C20dm) already train through Jun 30. T87 asks whether a
short extra pass over the last month, on top of those weights, helps on the next weeks.

## Network and fine-tune (fixed now)

`train/exp/t87/dualnet87.py` is a copy of `train/exp/t77/dualnet77.py` (itself a copy of `train/exp/t46/dualnet.py`,
which is not edited). It adds three opt-in options. Without them it behaves as dualnet77.py / dualnet.py byte for byte.

- `--ft TAG:START:END[,...]`: after the base run's outputs are written, fine-tune once per window. Each window starts
  from the base run's readout.
- `--ft-epochs 4`, `--ft-lr-frac 0.15`.
- `--init PT`: load a saved EMA state dict instead of training (no training epochs).

Every run uses the Da settings of T47/T52: `--single-head`, W64, lags −2..+2, 40 epochs, lr 1e-3, wd 1e-2, dropout 0.1,
noise 0.05, EMA 0.999 readout. Seeds are 0, 1 and 2.

**Fine-tune recipe, one setting only (Da-FT):**

| Item | Value |
|---|---|
| Start | the base run's EMA 0.999 readout (the weights the candidates ship) |
| Rows | the training rows whose time is inside the window, all 24 hours (single-head) |
| Epochs | 4 |
| Learning rate | 0.15 × 1e-3 = 1.5e-4, cosine-annealed to 0 per step over the 4 epochs, no warm-up |
| Optimiser | a fresh AdamW, wd 1e-2 |
| Batch | 32, shuffled |
| Augmentation | input noise 0.05, dropout 0.1, gradient clip 1.0 (as in training) |
| Readout | the final fine-tuned weights. No EMA: an EMA 0.999 over ≤ 96 steps would keep ≥ 90 % of the start. |
| Unchanged | normalisation statistics, the hour bias base and the static fields, all from the base training range |
| RNG | torch and numpy reseeded with seed + 8700 + window index after the base outputs are written. The base outputs are therefore those of plain Da. |

**Windows (training-range end → fine-tune window):**

| Fold | Trained on | Primary window `ft` (decides) | Secondary (reported only) | Scored on |
|---|---|---|---|---|
| V2 | ≤ Jun 15 | Jun 1-15 | `ft30`: May 17-Jun 15 (last 30 days) | Jun 16-30 |
| V1 | ≤ May 31 | May 1-31 | `fth`: May 15-31 | Jun 1-30 |
| VM | ≤ Apr 30 | Apr 1-30 | none | May 1-31 |
| full | ≤ Jun 30 (bh-t52-da weights) | Jun 1-30 | none | test (July) |

The V2 and V1 primary windows are the ones the task names (V2 "fine-tuned on Jun 1-15", V1 "May 1-31"). The full-data
window is the last 30 days. VM follows the last-month rule.

## Runs (private Kaggle GPU kernel `bh-t87`, T4 ×2)

- **Full data, run first:** `--init` with T52Da_full_s{0,1,2}.pt from bh-t52-da. Each .pt must match the sha256 in
  `models/manifest.json` "c18a". The base test predictions recomputed from the loaded weights are compared with
  bh-t52-da's T52Da_full_s{k}_test_scored.npy, and the max |Δ| is recorded. Then the fine-tune runs on Jun 1-30. The
  outputs are the fine-tuned test predictions and the .pt. These are used only if the rule below passes.
- **Folds:** {V2, V1, VM} × seeds 0-2 = 9 runs. Each one trains plain Da from scratch, because T77's V2/V1 runs were
  `--light` and saved no weights. It writes the base validation predictions, then the fine-tuned ones for each window
  of its fold. Base and fine-tuned predictions come from the same run, so the comparison is paired by seed.
- If the GPU kernel waits in the queue for more than 3 hours, T87 stops and reports.

## Evaluation (private Kaggle CPU kernel `bh-t87-eval`, `t87_eval.py`)

The analogs are built as in `train/exp/t77/t77_eval.py` (for V2, V1) and `train/exp/t80/t80_eval.py` (for VM), the
C20d analog:

- [ens20, Da, zoo add_tau10, LGBr, rollout] with weights19 and the C17b 00 UTC alphas;
- the U/V distance gate on the U-Net slot;
- the zoo side, the 00 UTC model, the rollout and the gate distance are refitted per fold;
- on V2, ens20 and LGBr are the V1-fold predictions restricted to Jun 16-30, as in T66/T77. Only the Da half of the slot
  has seen Jun 1-15.

**Reference checks.** With the T47/T51 Da3 in the slot, the analogs must reproduce the earlier numbers within 1e-6:

| Analog | V1 | V2 | VM |
|---|---|---|---|
| C20d | 0.4983326306977176 | 0.49813751159975306 | 0.4514645054474772 |
| C19 | 0.497852595870631 | 0.4974393953894305 | 0.4510380767765285 |

**Members.** Da = the float32 3-seed mean of the fold's runs, RH clipped. The slot is 0.5 ens20 + 0.5 Da. The reference
is the fold's own base runs (plain Da, the same kernel and seeds).

Per fold and per window, the report gives:

- score and gain vs the base;
- gain per variable, −Δr_v / 4, where r_v = RMSE_v / C_v;
- gain_RHT = RH + T and gain_UV = U + V;
- the paired day-bootstrap p5 (10-day draws, 1e4, seed 0) and the 5-day block gains;
- per-seed paired gains (each fine-tuned seed against its own base seed);
- standalone scored-hour scores;
- the "RH/T only" mix (fine-tuned RH/T channels, base U/V channels).

## Decision (fixed now)

- **pass** if gain_RHT(V2, `ft`) ≥ +0.0005 **and** gain_RHT(V1, `ft`) ≥ −0.0005. These are 3-seed means in the C20d
  analog.
- **take_UV** if gain_UV(V1, `ft`) ≥ 0 **and** gain_UV(VM, `ft`) ≥ 0. The U/V numbers must not worsen on V1 nor VM.
  - pass and take_UV: the candidates use Da-FT for all four variables.
  - pass and not take_UV: the candidates use Da-FT for RH and T, and the original Da for U and V.
- If the rule does not pass, the full-data fine-tuned seeds are not used and nothing is built.
- These are reported but do not change the decision: p5, blocks, per-seed numbers, VM RH/T, and the secondary windows.

## Build (only if the rule passes; private Kaggle CPU kernel `bh-t87-build`, `t87_build.py`)

The build is the `train/exp/t77/t77_build.py` path.

- **Rebuild checks:**
  - C19 is rebuilt from the bh-t62-build members, and its csv sha256 must equal C19.zip's csv.
  - C20d is rebuilt with the T66 ZN, and its csv sha256 must equal 16bc8762….
  - C20dm is rebuilt as C20d + the C19m shift, and its csv sha256 must equal fa50f3cb….
  - The reference files are in `train/exp/t66/out/bh-t66-build-add_tau10/out/`.
- **C27f:** C20d with the Da half of the U-Net slot replaced:
  - DA3 = the mean of the 3 T52 Da seeds; ENS = 2 SLOT − DA3;
  - DAf = the mean of the 3 full-data Da-FT seeds, with its U/V channels set to DA3 if not take_UV;
  - SLOTf = 0.5 ENS + 0.5 DAf.
  Everything else is as in C20d, and the gate acts on the new slot.
- **C27fm:** C27f + the C19m shift (λ RH −0.2534, V +0.1102, D from the C19 members). Rounded to 3 decimals, RH clipped.
- **Checks:** sanity (columns, ids, rows, finite, no NaN, RH in [0, 100]), csv and zip sha256, and mean |Δ| vs C20d and
  C20dm.
- **Self-test** (smoke kernel): DAf = DA3. C27f must then equal C20d, and C27fm must equal C20dm, within the 3-decimal
  rounding.
