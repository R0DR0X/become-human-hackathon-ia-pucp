# T46: dual-grid, hour-specialised U-Net (last neural bet, L80)

**Result: no pass.** In the C17b analog, against the matched baseline B, the 2-seed dualnet gains **+0.00307 on V1**
(p5 +0.00182, all six 5-day blocks positive). On **VM it loses −0.00131** (p5 −0.00227, five of six blocks negative).
The bar is ≥ +0.0015 on both folds with p5 > 0, so it fails on VM. No full-data recipe follows from it.

## Model (`dualnet.py`)

**Fine branch: the `unet.py` default path, unchanged.**
- Config: W64, lags −2..+2, `--target bias`.
- Inputs: the interpolated GFS lags, the hour/cell bias channel, 7 static terrain channels and the hour harmonics.
- It keeps `unet.py`'s 3-conv coarse stem at the input and the 8 learned static maps.
- `unet.py` runs its whole experiment at import time, so its `Block` and its data pipeline are copied verbatim rather
  than imported. `check_dualnet.py fine` proves they are identical (see Checks).

**Coarse branch (new, 304,192 parameters, under the 500k limit).**
- Inputs, on the full 17×13 GFS grid: the 4 variables × lags −2..+2, plus three derived fields per lag (divergence,
  relative vorticity, dew point), plus the hour harmonics. That is 37 channels, normalised on the fold's training rows.
- Encoder:
  - two stride-2 stages, 17×13 → 9×7 → 5×4;
  - a global context vector;
  - an upsampling path back to 17×13;
  - GroupNorm and GELU.
- So every output cell sees the whole grid, and a margin cell outside the WRF footprint changes the output (checked).
- Its 32-channel map goes through grid_sample onto the 70×35 grid, with fam_a.py's orientation: GFS row 0 = north,
  WRF row 0 = south (checked: the sampled GFS lat/lon equal the WRF lat/lon within 1e-5).
- That map is then:
  - dropout 0.1;
  - replicate-padded to 72×40;
  - average-pooled and concatenated at the bottleneck (9×5) and at the first decoder level (18×10).

**Heads, loss and training.**
- Seven zero-initialised 1×1 heads, one per scored hour 03, 06, …, 21 UTC.
- Each training hour goes to its nearest head by non-circular hour distance: 02 and 04 → 03, 22 and 23 → 21.
- 00 and 01 UTC are not loss rows (V1: 2,051 of 2,239). They remain inputs, lags and part of the bias.
- At 00 UTC the output is the base GFS + 00 UTC bias. This was pre-registered as the primary choice, because no head
  was trained there. The head-03 output at 00 UTC is saved as diagnostic D03.
- Target: (Y − (GFS + bias)) / C. Training: AdamW wd 1e-2, OneCycle (lr 1e-3, pct 0.15), 40 epochs, batch 32, noise
  0.05, dropout 0.1, grad clip 1, EMA 0.999 readout. All of these are as `unet.py`.
- Total: **8,771,820 parameters**, against 8,220,308 for the T31B U-Net.

## Runs (Colab T4; columns as in T44: *plain* = the float16 scored-hour file; +h00 = 00 UTC model with the C13h alphas)

| Run | V1 s0 plain / +h00 | V1 s1 | VM s0 | VM s1 |
|---|---|---|---|---|
| B (T31B, matched baseline) | 0.46233 / 0.46402 | 0.45777 / 0.46010 | 0.41288 / 0.41435 | 0.41667 / 0.41812 |
| **D (dualnet)** | **0.46745 / 0.47060** | **0.46716 / 0.47027** | 0.40408 / 0.40625 | 0.40507 / 0.40723 |
| D03 (head 03 at 00 UTC) | 0.45437 / 0.46924 | 0.45528 / 0.46917 | 0.40284 / 0.40628 | 0.40378 / 0.40725 |
| N (T44 null, s2 / s3) | 0.45869 / 0.46055 | 0.46160 / 0.46373 | 0.41208 / 0.41370 | 0.41313 / 0.41487 |

The run minutes for D were 11.4, 8.5, 8.9 and 7.7, in two GPU streams.

## Evaluation (`t46_eval.py`, which is T44's protocol; `train/exp/out/t46/t46_eval.{json,log}`)

The slot design follows T44:
- The C17b per-variable weights are applied on [U-Net slot, zoo5, LGBr], then the 00 UTC model.
- The U-Net slot is 0.5 ens + 0.5 Y, with Y the 2-seed mean of D, B or N.
- The bootstrap is a paired day bootstrap: 10 days without replacement, 10,000 draws, seed 0.

C17b_B scores 0.49369 on V1 and 0.44754 on VM. Both reproduce T44, and the self-test gives all gains exactly 0.

| Comparison | V1 gain (p5) | VM gain (p5) | V1 5-day blocks (1e-4) | VM 5-day blocks (1e-4) | Pass |
|---|---|---|---|---|---|
| **C17b_D − C17b_B (bar)** | **+0.00307 (+0.00182)** | **−0.00131 (−0.00227)** | +9 +37 +40 +48 +32 +12 | −2 −16 −24 +1 −17 −13 | **no** |
| C17b_D03 − C17b_B | +0.00256 (+0.00133) | −0.00134 (−0.00230) | +8 +33 +34 +40 +26 +6 | −3 −16 −24 0 −17 −13 | no |
| C17b_N − C17b_B (null) | +0.00037 (−0.00062) | −0.00027 (−0.00054) | −13 +3 −8 +24 +8 +6 | −1 +1 −8 −4 0 −4 | |

The dualnet alone against B, with p5 in brackets:

| | V1 plain | VM plain | V1 + h00 | VM + h00 |
|---|---|---|---|---|
| D | **+0.00675** (+0.00132) | −0.01083 (−0.01391) | **+0.00814** (+0.00258) | −0.01000 (−0.01311) |
| D03 | −0.00481 (−0.01025) | −0.01177 (−0.01495) | +0.00694 (+0.00154) | −0.00997 (−0.01309) |
| N (null) | +0.00055 (−0.00313) | −0.00187 (−0.00284) | +0.00052 (−0.00318) | −0.00165 (−0.00262) |

## Reading

- **June (V1): a real wind gain.**
  - Alone, the change in r against B is U −0.0172 and V −0.0167. RH is +0.0081 and T −0.0011.
  - Inside the blend: U −0.0050, V −0.0049, RH −0.0012, T −0.0012.
  - Every block is positive, and the gain is 8× the null control.
  - This is the largest blended U-Net gain since C17b, and it sits mostly at the hours other than 00 UTC (+0.00288 of
    +0.00307).
- **May (VM): a loss in RH and T.**
  - Alone, the change in r is RH +0.0235 and T +0.0158.
  - The wind is about neutral: U −0.0006, V +0.0047.
  - The blend keeps the sign: RH +0.0042, T +0.0019, U −0.0013, V +0.0004.
  - VM trains on only 64 days (1,392 loss rows, about 200 per head), and T44's H variant (00/01 UTC out of the loss)
    already lost RH and T on VM (−0.0038 alone + h00). So the data fragmentation and the loss-row exclusion are the
    likely causes. The coarse branch is a less likely cause, because the wind does not degrade. This is not ablated.
- **The 00 UTC choice:** the pre-registered base at 00 UTC beats head 03 at 00 UTC on both folds.
- **Wind-only use (post hoc, not pre-registered).** This means B in the RH and T half of the slot and D in the U and V
  half.
  - The score is separable by variable, so the gain is exact from the per-variable changes: −(dr_U + dr_V)/4.
  - That gives V1 +0.0025 and VM +0.0002, which still fails the VM bar.

## Checks (`check_dualnet.py`, CPU, 2 threads)

- `unit`: 15/15 PASS.
  - Head routing.
  - Divergence and vorticity against analytic fields (error 2e-7), and dew point.
  - grid_sample orientation.
  - Coarse encoder size of 304,192.
  - Zero-init output and per-sample head selection.
  - Sensitivity to a margin cell.
  - 00/01 UTC out of the loss.
  - The RED run before `dualnet.py` existed failed with `ModuleNotFoundError: No module named 'dualnet'`.
- `fine`: 11/11 PASS.
  - The sha256 digests of Gn_t, Xn_t, base_t, corr_t, S_t, GRID, idx_t and h_t, and of the fine and coarse-stem
    features of all 3,727 samples, equal `t10_check.py` on `unet.py` (W64 / lr 1e-3 / seed 0, the T31B config).
- `smoke`: 6/6 PASS.
  - A 1-epoch, 64-row run writes the float16 scored-hour file (V1: 232 rows) and the 00 UTC diagnostic.
  - The 00 UTC rows equal GFS + 00 UTC bias.
  - `--light` writes no test files.
- Full check: 374 s, 2.8 GB peak RSS (in the `t10_check` subprocess).

```
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python train/exp/t46/check_dualnet.py unit fine smoke
STREAMS=2 bash train/exp/t46/colab_t46.sh train/exp/t46/t46.txt
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python train/exp/t46/t46_eval.py --json train/exp/out/t46/t46_eval.json
python train/exp/t46/t46_eval.py --json <tmp>.json --self-test      # every slot := B, all gains exactly 0
```

## Compute

- **Colab T4:** one session, 09:25–09:48 UTC, about **0.39 GPU-hours** of wall time.
  - 4 runs, 36.5 run-minutes in 2 streams.
  - Kaggle was used only to download the competition data onto the VM, with the token deleted right after.
- **Local CPU:** checks 6.2 min; eval 6 s and 0.4 GB.

## Files

- **Code:** `train/exp/t46/{dualnet.py, check_dualnet.py, colab_t46.sh, colab_runner.sh, t46.txt, t46_eval.py, README.md}`.
- **Outputs** (`train/exp/out/t46/`, git-ignored, 20 MB):
  - `T46D_{v1,vm}_s{0,1}`, each as `.json` + `_val_scored.npy` + `_val_h03at00.npy` (float16).
  - `colab_sweep_log.txt`, `colab_epochs_log.txt`, `t46_eval.{json,log}`.

# T47: dual-grid ablations (L81)

**Result: no pass.** Neither ablation meets the bar (≥ +0.0015 on both folds, p5 > 0). Both remove most of T46's
May loss, but the May gain stays inside noise and the June gain shrinks a little.

| C17b_Y − C17b_B (bar) | V1 gain (p5) | VM gain (p5) | V1 5-day blocks (1e-4) | VM 5-day blocks (1e-4) | Pass |
|---|---|---|---|---|---|
| **Da** `--single-head` | +0.00229 (+0.00109) | +0.00047 (−0.00036) | +6 +24 +28 +35 +29 +12 | +7 +6 −11 +10 +6 +12 | no |
| **Db** `--keep-hours 0,1` | +0.00288 (+0.00127) | −0.00011 (−0.00100) | +5 +46 +29 +50 +27 +10 | 0 −3 −20 +7 +4 +7 | no |
| D (T46, reference) | +0.00307 (+0.00182) | −0.00131 (−0.00227) | +9 +37 +40 +48 +32 +12 | −2 −16 −24 +1 −17 −13 | no |
| N (T44 null) | +0.00037 (−0.00062) | −0.00027 (−0.00054) | −13 +3 −8 +24 +8 +6 | −1 +1 −8 −4 0 −4 | |

Diagnostics with the 00 UTC rows of Da and Db replaced by GFS + 00 UTC bias (Da_b, Db_b) move the blended gains by
about +0.0002 on V1 and 0.0000 on VM. In the blend, the 00 UTC model covers that hour anyway.

## Options (opt-in in `dualnet.py`; the T46 default is byte-identical, see the proof)

- `--single-head` (Da): one zero-initialised 1×1 head (8,770,260 parameters), every training hour in the loss
  (V1: 2,239 loss rows, as `unet.py`), and the 00 UTC prediction taken from the model.
- `--keep-hours 0,1` (Db): T46's seven heads with 00/01 UTC in the loss, routed to head 03. The 00 UTC prediction is
  taken from the model.
- When 00 UTC comes from the model, the diagnostic file is `<name>_val_base00.npy` (GFS + 00 UTC bias) instead of
  `_val_h03at00.npy`. The json then gains `loss_hours`, `loss_skip_hours`, `at00` and `val_score_base_at00`.

## Runs (Colab T4; *plain* = the float16 scored-hour file, +h00 = with the 00 UTC model, C13h alphas)

| Run | V1 s0 plain / +h00 | V1 s1 | VM s0 | VM s1 |
|---|---|---|---|---|
| B (T31B) | 0.46233 / 0.46402 | 0.45777 / 0.46010 | 0.41288 / 0.41435 | 0.41667 / 0.41812 |
| **Da** | 0.46304 / 0.46530 | 0.46935 / 0.47117 | 0.41399 / 0.41543 | 0.41392 / 0.41532 |
| **Db** | 0.46848 / 0.47071 | 0.46814 / 0.47014 | 0.41247 / 0.41380 | 0.41003 / 0.41141 |
| D (T46) | 0.46745 / 0.47060 | 0.46716 / 0.47027 | 0.40408 / 0.40625 | 0.40507 / 0.40723 |

The run minutes were 13.8–13.9 for V1 and 9.7–9.8 for VM, in two GPU streams.

Alone against B, + h00, with p5 in brackets and the change of r = RMSE / C as RH, T, U, V:
- Da: V1 +0.00690 (+0.00216), dr −0.0050 −0.0066 −0.0097 −0.0063. VM −0.00063 (−0.00341), dr +0.0031 +0.0010 −0.0023
  +0.0008.
- Db: V1 +0.00897 (+0.00243), dr −0.0015 −0.0077 −0.0139 −0.0128. VM −0.00359 (−0.00653), dr +0.0059 +0.0072 −0.0015
  +0.0027.
- D: V1 +0.00814, VM −0.01000.
- N: V1 +0.00052, VM −0.00165.

## Reading

- **The May loss came mostly from dropping 00/01 UTC from the loss.** Putting those hours back (Db) cuts D's May RH/T
  damage alone from +0.0217 / +0.0136 to +0.0059 / +0.0072. In the blend that takes VM from −0.00131 to −0.00011.
- A single head (Da) cuts the damage further, to +0.0031 / +0.0010. Its VM blend gain of +0.00047 is about the null's
  size (|N| 0.00027), with p5 < 0.
- **The June wind gain is mostly a property of the hour heads.** U+V in the blend: D −0.0099, Db −0.0091, Da −0.0061.
  The coarse branch alone (Da) keeps about 60% of it.
- Hour heads help June wind and hurt May RH/T, so no single variant wins on both folds. The hour-head and coarse-branch
  gains appear only in June. May trains on 64 days, which is too few for them to show there.
- No full-data recipe follows: neither variant passes.

## Default-path proof (`proof_default_t47.sh`, on the Colab VM CPU, CUDA hidden; `train/exp/out/t46/t47_proof/`)

This compares the T46 `dualnet.py` (git HEAD, sha256 addf6393…) with the T47 one (21fbdd4a…), both run with the T46
default arguments (V1, seed 0):
- `--check-fine` digests: identical (9 fields).
- 1-epoch runs without `--light`: `e1_val_scored.npy` 16e39d0b…, `e1_val_h03at00.npy` 113a9d2d… and
  `e1_test_scored.npy` 41509b53… are identical. So is the saved state_dict, and so is the json (minus wall time and
  `--out`). `val_score` is 0.30435 in both.
- **ALL_IDENTICAL true.**

## Checks (local CPU, 2 threads)

- `check_dualnet.py unit variants`: 37/37 PASS (15 unit + 22 variants) in 276 s, 2.6 GB peak.
  - `variants` covers the loss hours, head routing, the one-head model, and `--keep-hours 5` exiting 2 with a message.
  - Its two 1-epoch smoke runs show 00 UTC from the model and `_val_base00.npy` = GFS + bias.
- `smoke`: 6/6 PASS in 156 s.
- `t47_eval.py --self-test`: every bar gain is exactly 0, and C17b reproduces T41 within 4e-6.

```
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python train/exp/t46/check_dualnet.py unit variants smoke
bash train/exp/t46/colab_t47.sh start      # then: launch (only after a dropped connection) / poll / fetch / stop
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python train/exp/t46/t47_eval.py --json train/exp/out/t46/t47_eval.json
```

## Compute

- **Colab T4:** one session, 17:02–18:19 UTC, about **1.3 GPU-hours** of wall time.
  - The sweep took 17:13–18:05 (8 runs, 94 run-minutes in 2 streams).
  - The rest of the time went to the niced CPU proof, which was starved by the sweep: 42 min for the old 1-epoch run
    and 9 min for the new one.
- **Local CPU:** checks 7.2 min; eval 6 s and 0.4 GB.

## Files

- **Code:** `train/exp/t46/{dualnet.py (opt-ins), check_dualnet.py (variants), colab_runner.sh (log TAG), colab_t47.sh,
  proof_default_t47.sh, t47.txt, t47_eval.py}`.
- **Outputs** (`train/exp/out/t46/`, git-ignored):
  - `T47{Da,Db}_{v1,vm}_s{0,1}`, each as `.json` + `_val_scored.npy` + `_val_base00.npy`.
  - `t47_colab_{sweep,epochs}_log.txt`, `t47_eval.{json,log}`, `t47_proof/`.
