# T67 pre-registration: Da config diversity in the C19 analog (S32)

Written 2026-12-01, before any T67 run was trained or scored. Nothing below is changed after the scores are seen. The
numbers are reported, not gating (S32): C20v and C20v+m are built whatever the gains are. This file only fixes WHICH set
of variants goes into the build.

## Motivation

- L15: on the U-Nets, config diversity beat same-config seeds. 8 diverse members scored 0.4734 on V1, against 0.4722
  for 8 base members.
- L101: Da seeds saturate at 3. On V1, Da5 / Da7 / Da10 gain +0.00009 / +0.00016 / +0.00017 over Da3.
- T61 option 5: widen the Da slot with config variants instead of more seeds.

## Runs (private Kaggle GPU, `bh-t67` for V1/VM twins and `bh-t67-full` for full data)

`train/exp/t67/dualnet67.py` is a copy of `t56/dualnet56.py`, which is itself a copy of `t46/dualnet.py`. Neither original
is edited. Every variant uses the Da settings (`--single-head`, W64, lags −2..+2, 40 epochs, lr 1e-3, EMA 0.999 readout)
and changes exactly one thing (`t67_variants.py`):

| Key | Change |
|---|---|
| TH | `--thermo`: dew-point RH/T of the fine interpolated GFS adjusted to the DEM height, as `unet.py --thermo` (L10) |
| HD | `--hdiff`: static channel DEM − GFS-box-mean DEM, as `unet.py --hdiff` |
| DO | `--doury`: two-step fine input standardisation, as `unet.py --doury` |
| L1 | `--lags -1,0,1` (lag window ±1 h) |
| L4 | `--lags -4,...,4` (lag window ±4 h) |
| W96 | `--width 96` (×1.5) |

Each variant runs seeds 0 and 1 on V1 and VM (24 runs). Full data (`--split full`) uses the same seeds (12 runs). The
full-data runs are all trained in parallel with the V1/VM runs, because GPU queue time is the bottleneck (T57). The build
uses only the chosen subset below.

## Scoring (`t67_eval.py`, private Kaggle CPU kernel `bh-t67-eval`)

- **Reference: the C19 analog.** It is `train/exp/t62/t62_val.py` "C19" with the same inputs and members: [ens, Da, zoo5
  a1, LGBr, R], the noU rollout weights (RH/T 0.15, U 0, V 0.10), the C17b 00 UTC alphas, and the U/V distance gate
  (κ 0.12, d0 1.5). Da = Da3 = the 3 Da runs of C18a/C19 (`bh-t58-da`, sha256-checked). The analog must reproduce
  bh-t62-val's C19 score (V1 0.497853, VM 0.451038) within 1e-6.
- Each candidate changes only the Da member. It is replaced by Y = the **equal-weight per-run mean** (float32, RH clipped) of:
  - `add_<v>` = Da3 runs + the 2 seeds of variant v (5 runs). This ranks the variants.
  - **A** = Da3 runs + all 12 variant runs (15 runs): "the mean of 3 Da + the variants, equal weights".
  - **B** = Da3 runs + the 4 runs of the **two best variants** (7 runs). "Best" means the highest V1 gain of `add_<v>`
    over the C19 analog, among variants whose VM `add_<v>` gain is ≥ −0.0015 (VM veto). If fewer than 2 qualify, the
    rest are filled by V1 gain.
- Reported per candidate and fold: score, gain vs the C19 analog, per-variable dr, paired day-bootstrap p5 (10-day draws,
  1e4, seed 0), 5-day block gains, and the L94 verdict for information only.

## Choice for the build (fixed now)

- **B if B beats A on both folds** (V1 gain_B > V1 gain_A **and** VM gain_B > VM gain_A), **else A**.
  - Reason: B is selected on V1, so its V1 gain is biased upward. VM is the only fold the selection does not see. A uses
    no selection, so it is the default.
- C20v = C19 with the Da half of the U-Net slot = the equal-weight mean of the 3 full-data Da seeds (`bh-t52-da`) + the
  2 full-data seeds of every chosen variant. Everything else is unchanged, including the gate, which acts on the new slot.
- C20v+m = C20v + the C19m period-mean shift: λ RH −0.2534, V +0.1102 (T63, L110), with D_v taken from the C19 members
  (ZOOA1 − SLOT of `bh-t62-build`).

## Diagnostics only (never used to choose)

- `swap_<v>`: the variant alone (2 seeds) in place of Da3.
- Plain scored-hour scores of every run and of each variant's 2-seed mean.
- Same-config controls, which separate "more runs" from "more configs": Ctl5 / Ctl7 / Ctl13 = Da3 + the T56 Kaggle Da
  readouts s3–4 / s3–6 / s0–9 (`bh-t56`). Ctl5 matches `add_<v>` (5 runs). Ctl7 matches B (7 runs). Ctl13 is the closest
  available match to A (15 runs).
