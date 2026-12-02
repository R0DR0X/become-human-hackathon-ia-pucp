# T80: DayNet, a whole-day spatio-temporal net from scratch (S38, S40)

**Result: no pass, no candidate.** Neither version of DayNet is promising under the pre-registered rule
(`PREREG.md`, with amendments A1 and A2 written before the analog scores they govern). The full-data runs were trained
speculatively in the same GPU kernels and are not used. Everything ran on private Kaggle kernels (S25); nothing was
submitted or made public.

## The net (`daynet.py`, 5,477,396 parameters)

One sample is one WRF day: 30 GFS frames on the full 17×13 grid (D−1 18 UTC … D 23 UTC; 4 variables, divergence,
vorticity, dew point, hour sin/cos). The pipeline is:

1. A shared per-frame conv encoder (GroupNorm, 48 ch at 17×13, then 96 ch at 9×7 tokens). 150k parameters.
2. A temporal transformer: learned frame embeddings, 3 blocks, each with 4-head attention across the 30 frames at
   every token position, an MLP, and a per-frame spatial conv mix. 474k parameters.
3. A per-hour decoder: tokens plus the frame map at 17×13, then grid_sample onto 70×35. 83k parameters.
4. The GroupNorm U-Net fine branch, width 48 (the dualnet/unet.py `Block`). Its inputs are the interpolated GFS of that
   hour, the bias channel, 7 terrain channels, the hour and 8 learned maps. 4.77M parameters.

The output is the residual over the bias base for all 24 hours jointly. The loss is MSE with scored hours ×2
(00 UTC included). Training: 40 epochs, AdamW lr 1e-3, OneCycle, EMA 0.999, noise 0.05, fixed seeds.

Data, bias base, normalisation, terrain and grid are copied from `t46/dualnet.py`. `unet.py` and `t46/dualnet.py` are
untouched: `check80.py` verified their sha256 on Kaggle.

- **N** (pre-registered): batch of 2 days.
- **N1** (amendment A1): batch of 1 day. With 2-day batches there are only 1880 (V1) / 1280 (VM) steps, so the EMA
  readout still kept 15 % / 28 % of the zero-initialised weights.

## Standalone scored-hour scores (same folds)

| | V1 seeds | V1 2-seed mean | VM seeds | VM 2-seed mean |
|---|---|---|---|---|
| N | 0.43803, 0.42931 | 0.43656 | 0.36878, 0.37310 | 0.37227 |
| N1 | 0.45165, 0.45029 | 0.45798 | 0.37564, 0.38677 | 0.38485 |
| Da | 0.46457, 0.46876, 0.46942 (T77 plain-Da retrain) | Da2 0.47386, Da3 0.47677 (reference runs) | not computed | Da2 0.41689, Da3 0.41782 |
| ens20 analog | | 0.47416 | | 0.41669 |

A2 gate ("clearly superior": per-seed N1 ≥ Da + 0.005 on V1 and ≥ Da − 0.005 on VM): **not met.** N1 V1 is 0.4510
against ≈ 0.4676 for Da (per-seed mean of the T77 plain-Da retrain; the reference Da2 2-seed mean is 0.47386). N1 VM
is 0.3812, about 0.03 below Da (Da2 VM 0.41689). Both conditions fail, so the original rule applies.

## C20d analog gains (reproduces bh-t78-val's C20d exactly: Δ 0.0 on both folds)

Gains are vs the C20d analog: V1 0.4983326, VM 0.4514645. Per-variable contributions are −dr_v/4 and sum to the
gain. (a) = the net as an extra third of the U-Net slot. (b) = the net replacing Da.

| Version, config | Fold | Gain | RH | T | U | V | RH+T | U+V | p5 | Blocks + |
|---|---|---|---|---|---|---|---|---|---|---|
| N (a) third | V1 | −0.00053 | −0.00000 | −0.00030 | +0.00002 | −0.00025 | −0.00030 | −0.00023 | −0.00182 | 3/6 |
| N (b) replace Da | V1 | −0.00246 | −0.00031 | −0.00066 | −0.00070 | −0.00079 | −0.00097 | −0.00149 | −0.00449 | 0/6 |
| N (a) | VM | −0.00351 | −0.00138 | −0.00096 | −0.00040 | −0.00077 | −0.00234 | −0.00117 | | 0/6 |
| N (b) | VM | −0.00607 | −0.00214 | −0.00147 | −0.00111 | −0.00134 | −0.00361 | −0.00245 | | 0/6 |
| **N1 (a) third** | V1 | **−0.00070** | −0.00006 | −0.00030 | +0.00001 | −0.00034 | **−0.00036** | −0.00033 | −0.00155 | 3/6 |
| N1 (b) replace Da | V1 | −0.00226 | −0.00031 | −0.00064 | −0.00052 | −0.00080 | −0.00095 | −0.00132 | −0.00358 | 0/6 |
| N1 (a) | VM | −0.00238 | −0.00077 | −0.00068 | −0.00042 | −0.00051 | −0.00145 | −0.00093 | −0.00324 | 0/6 |
| N1 (b) | VM | −0.00444 | −0.00122 | −0.00104 | −0.00122 | −0.00095 | −0.00227 | −0.00217 | −0.00580 | 0/6 |

The per-seed configurations agree in sign. See `out/bh-t80-eval*/out/t80_eval*.json`.

## Decision

For both versions the chosen config is (a). Its V1 RH+T gain is −0.00030 (N) and −0.00036 (N1), below the +0.0005 bar.
Neither net alone beats Da2 on V1. Both are **not promising**, so C25 / C25m are not built and the full-data seeds
(`T80N_full_s*`, `T80N1_full_s*`) are unused.

Reading: learning the whole day end to end does not beat the hour-local nets. With 94 training days, the day-level
transformer sees about 25× fewer independent samples than the hour-level nets. It is 0.016 behind Da alone on V1 and
0.03 behind on VM. As a third of the slot it costs a little on T and V and is neutral on RH and U.

## Compute (private Kaggle kernels)

| Kernel | Type | What | Wall |
|---|---|---|---|
| bh-t80-smoke (v1, v2) | CPU | check80 (v1 failed only on a wrong expected row count, 240 vs 232: June has 29 days; fixed in v2), eval self-test, build self-tests | 9.3 + 8.9 min |
| bh-t80 | GPU T4×2 | N: 4 fold runs + 3 full | 21.3 min |
| bh-t80-n1 | GPU T4×2 | N1: 4 fold runs + 3 full | 23.8 min |
| bh-t80-eval, bh-t80-eval-n1 | CPU | C20d analog | 5.1 / 4.9 min |

GPU total is about 0.75 session-h (≈ 1.5 T4-h). Neither GPU kernel queued for more than about 15 min.

## Files

`daynet.py`, `t80_runs.py`, `check80.py`, `t80_eval.py`, `t80_build.py` (ready, never run on real runs; self-tested),
`kaggle_t80.sh` (`smoke | gpu | eval | build | status | fetch`, `VER=N1`), `PREREG.md`, `out/`.
