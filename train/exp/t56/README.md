# T56: wider Da (10 seeds) and snapshot readout vs the C18a analog (S29, S30)

**Result: no pass.** Neither primary meets the L94 rule against the C18a analog. Da10 gains +0.00017 on V1
(p5 −0.00021, 3 of 6 blocks positive). S10 (snapshot) gains +0.00043 on V1 (p5 −0.00035, 4 of 6 blocks). Both are
positive on VM (+0.00045 and +0.00075, p5 > 0), but VM is only a veto under L94. So no full-data members were trained
and C18c was not built.

Everything ran on private Kaggle kernels (S25). This PC only edited code, pushed kernels, uploaded one small private
dataset and fetched JSON and log files. Nothing was submitted.

## Pre-registration (written before any T56 run was scored)

- **Reference** = the C18a analog: C17b with its U-Net slot = 0.5 ens20 + 0.5 Da3, Da3 = mean of the three Da runs
  that validated C18a (`T47Da_<fold>_s0`, `T47Da_<fold>_s1`, `T51Da_<fold>_s2`, Colab), T41 per-variable weights,
  C13h 00 UTC alphas. Same protocol and member averaging as `train/exp/t55/t55_eval.py` (pack `bh-t55-pack`).
- **New runs**: `dualnet56.py` (a copy of `train/exp/t46/dualnet.py`, not edited) with the T47 Da settings
  (`--single-head`, W64, 40 epochs, lr 1e-3, EMA 0.999) and `--ema-extra 0.998,0.9995`, seeds 0–9 × V1/VM on Kaggle
  GPU. Seeds 3–9 are the new Da members; seeds 0–2 are reruns used only for the snapshot readout and diagnostics.
- **Snapshot readout** (L33 recipe, the average of three EMA readouts of one run): the float32 mean of the predictions
  of EMA 0.999, 0.998 and 0.9995 on the same training trajectory. The 0.999 readout of the same run is exactly the
  Da readout (`check56.py` proves the default path is unchanged).
- **Primary A**: Da10 = mean(Colab Da s0–2, Kaggle Da readout s3–9). **Primary B**: S10 = mean(Kaggle snapshot
  readouts s0–9). Each in the slot (0.5 ens + 0.5 Y) against the C18a analog.
- **Rule (L94)** for each primary: V1 gain ≥ +0.0015, V1 paired day-bootstrap p5 > 0 (10 days without replacement,
  1e4 draws, seed 0), ≥ 5 of 6 V1 five-day blocks positive, VM only a veto (fail if VM < −0.0015).
- **Choice for C18c**: S10 only if it passes and C17b_S10 − C17b_Da10 has a V1 gain > 0 with p5 > 0 (or Da10
  fails); else Da10 if it passes; else no full-data members and no C18c.
- **Diagnostics only** (never used to decide): Da10k (Kaggle Da readout s0–9), S10 − Da10k (readout effect on the
  same runs), Da3k − Da3 (Kaggle reruns vs Colab, same seeds), seed curve Da5 / Da7, per-seed slot gains and plain
  scores.
- **C18c** (only if a primary passes): 7 full-data seeds 3–9 (`--split full`, same flags) on Kaggle GPU; build on a
  Kaggle CPU kernel with the T52 pipeline (`t56_build.py`), rebuilding C17b and C18a in the same run and checking them
  against `C17b.csv` and `train/exp/out/cands/C18a.zip` (zip sha256 7af9ef78…, csv d679ae6d…). Variant s10 would
  also need full-data reruns of seeds 0–2.

## Results (`bh-t56`, `out/bh-t56/out/t56_eval.json`)

**Checks.**
- C17b reproduces T41: −2.9e-6 on V1, +3.9e-6 on VM.
- The C18a analog reproduces T51 exactly: C17b_Da3 − C17b is +0.00170 V1 (p5 +0.00056) and +0.00113 VM
  (p5 +0.00015).
- The Gram-based and direct blend scores agree within 1e-8.
- Self-test (every Kaggle file := Da3): every gain against the C18a analog is below 3e-9 in absolute value.
- `check56.py` (`bh-t56-smoke`) passes 23/23. Without `--ema-extra`, dualnet56 writes val, base00 and test files and
  a `.pt` byte-identical to dualnet.py. With the flag, the Da readout is still byte-identical.

**Gains against the C18a analog (C17b_Da3)**, slot 0.5 ens + 0.5 Y; blocks in 1e-4:

| Y | V1 gain | V1 p5 | V1 blocks | VM gain | VM p5 | dr RH, T, U, V (V1) | L94 |
|---|---|---|---|---|---|---|---|
| **Da10 (A)** | +0.00017 | −0.00021 | −1.5 +6.9 +4.2 +3.0 −2.1 −0.1 (3/6) | +0.00045 | +0.00027 | +.0001 .0000 −.0001 −.0007 | fail |
| **S10 (B)** | +0.00043 | −0.00035 | −3.3 +14.7 +15.1 +9.3 −13.5 +3.9 (4/6) | +0.00075 | +0.00055 | −.0008 +.0001 +.0002 −.0012 | fail |
| S10 − Da10 | +0.00026 | −0.00042 | 4/6 | +0.00030 | +0.00019 | | (choice) |
| Da10k (diag.) | +0.00029 | −0.00019 | 4/6 | +0.00040 | +0.00021 | | — |
| S10 − Da10k (readout, same runs) | +0.00014 | −0.00049 | 4/6 | +0.00036 | +0.00023 | | — |
| Da3k − Da3 (Kaggle vs Colab, seeds 0–2) | +0.00038 | −0.00013 | 3/6 | −0.00018 | −0.00038 | | — |
| Da5 / Da7 (seed curve) | +0.00009 / +0.00016 | < 0 | | +0.00035 / +0.00045 | > 0 | | — |

Blended scores: C17b 0.49442 / 0.44690; C18a analog 0.49611 / 0.44803; Da10 0.49629 / 0.44848; S10 0.49655 /
0.44878.

**Per seed** (plain alone, scored hours; slot = C17b_seed − C17b, in 1e-4):

| Seed | Da V1 | Da VM | Snap V1 | Snap VM | Da slot V1 / VM | Snap slot V1 / VM |
|---|---|---|---|---|---|---|
| Colab s0 / s1 / s2 | 0.46304 / 0.46935 / 0.46709 | 0.41399 / 0.41392 / 0.41349 | — | — | +1.7 / +8.8, +19.0 / +9.2, +9.0 / +7.5 | — |
| K s0 | 0.46597 | 0.41319 | 0.46636 | 0.41432 | +8.7 / +6.5 | +12.2 / +7.7 |
| K s1 | 0.46840 | 0.41302 | 0.46856 | 0.41526 | +16.2 / +6.6 | +18.9 / +10.6 |
| K s2 | 0.46951 | 0.41294 | 0.47028 | 0.41508 | +16.1 / +7.1 | +19.2 / +10.4 |
| K s3 | 0.46313 | 0.41551 | 0.46387 | 0.41808 | +3.9 / +15.3 | +6.9 / +20.2 |
| K s4 | 0.46578 | 0.41599 | 0.46666 | 0.41695 | +11.6 / +15.7 | +14.5 / +16.3 |
| K s5 | 0.46682 | 0.41372 | 0.46681 | 0.41570 | +12.0 / +10.0 | +14.0 / +13.3 |
| K s6 | 0.46559 | 0.41851 | 0.46668 | 0.42139 | +6.7 / +17.5 | +10.2 / +22.8 |
| K s7 | 0.46358 | 0.41493 | 0.46445 | 0.41687 | +3.8 / +12.8 | +8.0 / +16.1 |
| K s8 | 0.46659 | 0.41585 | 0.46742 | 0.41834 | +9.6 / +16.1 | +12.3 / +20.5 |
| K s9 | 0.46751 | 0.41341 | 0.46833 | 0.41568 | +11.8 / +6.0 | +15.0 / +10.4 |

Mean all-hours validation scores of the readouts (json, Kaggle s0–9): V1 EMA 0.999 0.46664, 0.998 0.44587, 0.9995
0.42739, snapshot 0.46729; VM 0.41499, 0.42079, 0.37478, 0.41705.

## Reading

- **Seed averaging is already saturated on V1 at 3 seeds.** Single seeds in the slot range from +0.0002 (Colab s0)
  to +0.0019 (Colab s1) over C17b on V1. The 10-seed mean gives +0.00187 over C17b, only +0.00017 above the 3-seed
  analog (+0.00170); 5 and 7 seeds give +0.00009 and +0.00016. More Da seeds reduce variance but add almost no V1
  skill. VM gains more (+0.00045).
- **The snapshot readout helps almost every run alone.** Against the Da readout of the same run, it is +0.0002 to
  +0.0011 on V1 (s5 −0.00001) and +0.0011 to +0.0029 on VM, which matches L33. In the blend that is only +0.00014 on V1
  for the same runs, with V1 blocks 1 and 5 negative. That is May-leaning, the same pattern as the late levers.
- Expected public effect from the L94 regression (≈ 0.85 × V1 gain): +0.0001 to +0.0004, which is below the noise of
  a 10-day public split. Not a candidate.

## Compute (private Kaggle kernels only)

| Kernel | Type | Content | Wall |
|---|---|---|---|
| dataset `bh-t56-da3` | private | 3 Colab Da runs × 2 folds (json + float16 npy, 26 MB) | — |
| `bh-t56-smoke` | CPU | `check56.py` (23/23 PASS), 8 tiny runs, eval self-test and smoke | 30.6 min |
| `bh-t56` | GPU, T4 ×2 | 20 runs (seeds 0–9 × V1/VM, 2 processes per GPU; V1 13.2–13.5 min, VM 9.2–9.4 min), eval | 59.2 min ≈ 1.0 session-h (2.0 T4-h) |

`bh-t56-full` and `bh-t56-build` were not run, because the rule failed.

## Files

- `dualnet56.py`: dualnet.py + opt-in `--ema-extra` (extra EMA copies on the same trajectory, snapshot files and json
  fields). Without the flag it behaves byte for byte as dualnet.py.
- `check56.py`: CPU proof (smoke kernel) that dualnet56 without and with `--ema-extra` writes the same Da files as
  dualnet.py (V1 light and full), and that the snapshot files are well formed.
- `t56_eval.py`: the evaluation and the L94 verdict, with `--self-test` (every Kaggle file := Da3, every gain vs the
  C18a analog ~0).
- `t56_build.py`: C17b + C18a rebuilt + C18c (logic of `train/exp/t52/t52_build.py`).
- `kaggle_t56.sh`: `da3 | smoke | gpu | eval | full [seeds] | build [--smoke] [da10|s10] | status | fetch`
  (`DRY=1` builds and parses the runner without pushing).
