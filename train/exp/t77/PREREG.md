# T77 pre-registration: dry-regime Da (S37)

Written on 2026-12-01, before any T77 run was trained or scored. Nothing below is changed after the scores are seen.

## Why

The wet-to-dry onset is near 2024-05-26 (L94). July (the test month) is drier still (L110). T66 found that a zoo member
refitted with extra weight on the dry-regime days gains on the V2 fold (Jun 16-30) and on V1 (add_tau10: V2 +0.00070,
V1 +0.00048 vs the C19 analog, L112), and that member is in C20d / C20dm (public 0.51481, L113). Da, the strongest
network in the slot (C18a, L99), weights every training day the same. T77 asks whether the same dry-regime weighting
helps Da.

## Network: Da-dry

`train/exp/t77/dualnet77.py` is a copy of `train/exp/t46/dualnet.py`, which is not edited. It adds two opt-in options:

- `--split V2`: the V2 fold of `train/common.py` (train ≤ 2024-06-15 23 UTC, validate 2024-06-16..30).
- `--dry-weight X`: a per-sample loss weight on the training rows. Nothing else changes: the bias, normalisation,
  sampling, schedule, EMA readout and outputs are as in dualnet.py.

| X | weight for t ≥ 2024-05-26 00 UTC | weight for t before the onset |
|---|---|---|
| w3 | 3 | 1 |
| tau10 | 1 | exp(−(onset − t) / 10 d), with t at hour resolution |

The weights are normalised to mean 1 over the loss rows. The loss is `(w[:, None] * se).mean(0).mean()`, where `se` is
the per-row, per-variable MSE in C units, as in dualnet.py. Without the options the script behaves as dualnet.py byte
for byte. `check77.py` proves this on the private Kaggle CPU kernel `bh-t77-smoke`. It also proves that `--dry-weight`
with all-unit weights gives the default output byte for byte.

Every run uses the Da settings of T47/T52: `--single-head`, W64, lags −2..+2, 40 epochs, lr 1e-3, EMA 0.999 readout.
Seeds are 0, 1 and 2. They are shared by the three configs (plain Da, w3, tau10). The weights consume no RNG, so the
three runs of one seed have the same initialisation and batch order. They are compared paired by seed.

## Runs (private Kaggle GPU)

- `bh-t77`: {Da, w3, tau10} × seeds 0-2 × {V2, V1} = 18 runs. Plain Da is retrained in the same kernel, so the
  reference is matched.
- `bh-t77-full`: {w3, tau10} × seeds 0-2 with `--split full` = 6 runs. These are trained in parallel with the fold runs
  because GPU queue time is the bottleneck (T57, T67). Only the config chosen below is ever used. If no config passes,
  the full runs are never used.
- If a GPU kernel sits in the queue for more than 3 hours, T77 stops and reports.

## Evaluation (private Kaggle CPU kernel `bh-t77-eval`, `t77_eval.py`)

The analogs are built exactly as in `train/exp/t66/t66_val.py`, with one change: the Da half of the U-Net slot
(slot = 0.5 ens20 + 0.5 Da) is the T77 runs of the fold.

- **V2 fold** (train ≤ Jun 15, validate Jun 16-30):
  - Da = the T77 runs trained on the V2 fold.
  - **ens20 and LGBr are the V1-fold predictions (trained ≤ May 31), restricted to Jun 16-30, as T66 did.** No V2 ens20
    or LGBr predictions exist. So in the V2 analog only the Da half of the slot has seen Jun 1-15.
  - The zoo side is refitted on ≤ Jun 15: zoo5 a1, DRY_tau10, the 00 UTC model, the rollout and the gate distance.
- **V1 fold** (train ≤ May 31, validate June; the veto): everything V1-fold, with Da = the T77 V1-fold runs.
- **Analogs:**
  - **C20d** (primary): C19 with the zoo slot at 03-21 UTC = (5 ZOOA1 + DRY_tau10) / 6, T66 add_tau10.
  - C19 (secondary, reported only).
- **Reference checks:** with the T47/T51 Da3 (`bh-t58-da`) in the slot, the C19 and C20d analogs must reproduce
  bh-t66-val within 1e-6. The targets are C19 V1 0.497853 / V2 0.497439, and add_tau10 V1 0.498333 / V2 0.498138.
- **Reported per fold, per analog and per config:**
  - score and gain vs plain Da (3-seed means, RH-clipped);
  - per-variable dr;
  - paired day-bootstrap p5 (10-day draws, 1e4, seed 0);
  - 5-day block gains;
  - the per-seed analog scores, with each single run in place of the 3-seed mean, and the paired per-seed gains;
  - the standalone scored-hour score of every run.

## Decision (fixed now)

For each config x in (w3, tau10):

- **gain_V2(x)** = C20d V2 analog score with the 3-seed Da-dry_x mean, minus the same with the 3-seed plain Da mean.
- **gain_V1(x)** = the same on V1.

A config **passes if gain_V2 ≥ +0.0005 and gain_V1 ≥ −0.0005**. Among the passing configs, the one with the highest
gain_V2 is picked. A tie within 1e-6 goes to w3, the milder one. If none passes, no full-data members are used and no
candidate is built. The p5 values, blocks and per-seed numbers are reported but do not change the decision.

## Build (only if a config passes; private Kaggle CPU kernel `bh-t77-build`, `t77_build.py`)

- **Rebuild checks:**
  - C19 is rebuilt from the bh-t62-build members, and its csv sha256 must equal C19.zip's.
  - C20d is rebuilt from the same members with ZOOA1 replaced by the T66 ZN (`t66_zoo.npz` of bh-t66-build, the
    add_tau10 build). Its csv sha256 must equal the T66 C20d csv (16bc8762…).
  - C20dm is rebuilt from that C20d plus the C19m shift. Its csv sha256 must equal the T66 C20dm csv (fa50f3cb…).
  - The reference files are in `train/exp/t66/out/bh-t66-build-add_tau10/out/`.
- **C20dy:** C20d with the Da half of the U-Net slot replaced by the mean of the 3 full-data Da-dry seeds of the picked
  config: SLOTy = 0.5 ENS + 0.5 DAy, with ENS = 2 SLOT − DA3 as in T67. Everything else is as in C20d. The U/V gate acts
  on the new slot.
- **C20dym** (= C20dy+m): C20dy + the C19m period-mean shift (λ RH −0.2534, V +0.1102), with D_v from the C19 members,
  as in C20dm. Rounded to 3 decimals; RH clipped.
- Sanity checks (columns, ids, rows, finite, no NaN, RH in [0, 100]), csv and zip sha256, and mean |Δ| vs C20d / C20dm.
- `--self-test` (in `bh-t77-smoke`) uses DAy = DA3. C20dy must then equal C20d, and C20dym must equal C20dm, within the
  3-decimal rounding.
