# T54 · Kaggle CPU kill tests and diagnostics from L97 (S29)

All fitting and scoring ran in private Kaggle CPU kernels. This PC only edited code, pushed kernels and downloaded the
JSON and log files (S25).

## Files
- `t54_lib.py`: the pre-registered settings, the AR rollout in PC space, the distance gate and the A + B/N fit. It also holds the L94 verdict.
- `t54_val.py`: kernel `bh-t54-val`. It refits zoo5 (V1 at 25/50/75/100 % of the training days, VM at 100 %) and the 00 UTC model, and rebuilds the C17b analog. Then it runs items (a), (b) and (c).
- `kaggle_t54.sh`: push, status and fetch (`val | build | status <slug> | fetch <slug>`; `SMOKE=3` runs a smoke version).
- `out/bh-t54-val/out/t54_val.json`: all the numbers. `out/bh-t54-val-smoke/`: the smoke run (3 GFS groups, so its zoo numbers mean nothing).
- No build script: neither (a) nor (b) passed L94.

Inputs are the same as `bh-t50-val`: the U-Net validation files from bh-sweep1, bh-unet6k, bh-unet7 and the private dataset bh-t50-v1members, plus LGBr from bh-t22b-v1 and bh-t22b-vm. The inputs are sha256-checked against `train/exp/t50/inputs_sha256.json`.

## Checks
- REF (the C17b analog) is V1 0.49443 and VM 0.44692, the same as bh-t50-val (+1.0e-5 and +1.8e-5 vs t41).
- The Gram-matrix SSE equals the materialised REF to a relative 2e-8.

## Decision rule (L94)
To pass, a candidate needs a V1 gain ≥ +0.0015, a paired day-bootstrap p5 > 0 on V1 (10 of the days, 10,000 draws), and at least 5 of the 6 V1 five-day blocks positive. VM is only a veto: the VM gain must not fall below −0.0015.

## (a) Linear autoregressive rollout in WRF PC space
Pre-registered setup:
- PCA: per variable, pixel-centred, on the fold's training WRF fields, top 75 components, divided by C_v.
- GFS: the interpolated field projected on the top 25 WRF components per variable at h−1, h and h+1, plus a one-hot hour.
- Model: a ridge on the increment z_h − z_{h−1}, teacher-forced on same-day transitions (no 23→00 transition).
- λ: chosen by rolling out the last 14 training days. It came out 0.1 for V1 and 0.3 for VM.
- Rollout: from the fold's 00 UTC model (T25), projected into PC space.
- Blending: the AR prediction is added as a 6th equal member of zoo5 (weight 1/6 inside the zoo slot) of the C17b analog.

| | V1 | VM |
|---|---|---|
| AR alone | 0.40670 (r 0.418 / 0.503 / 0.676 / 0.776) | 0.35331 |
| Blend gain vs C17b analog | **+0.00085** (p5 +0.00001, P>0 0.95) | +0.00048 (p5 −0.00024) |
| Blend Δr RH / T / U / V | −0.0027 / −0.0009 / +0.0004 / −0.0002 | +0.0008 / −0.0015 / +0.0001 / −0.0013 |
| 5-day block gains | +0.0007, +0.0025, +0.0011, +0.0006, +0.0000, +0.0002 (6/6) | −0.0001, +0.0008, +0.0001, −0.0001, +0.0023, −0.0001 |
| Day-mean error corr vs C17b analog | 0.785 | 0.763 |
| Raw error corr vs C17b analog / zoo5 / ens | 0.827 / 0.751 / 0.792 | 0.818 / 0.745 / 0.794 |
| Day-mean error corr vs zoo5 / ens | 0.754 / 0.734 | 0.731 / 0.725 |

- Kill test: survives. The gain is ≥ +0.0005 and the correlation is < 0.92.
- **L94: no pass.** The V1 gain of +0.00085 is below +0.0015. The other three checks pass (p5 > 0, 6/6 blocks, VM +0.00048).
- The AR member is the least-correlated member so far (0.75 raw vs zoo5; L76 had ens vs zoo at 0.89–0.92). It mostly helps V1 RH.
- In the inner selection the rollout beats 00 UTC persistence by about 6× in z-space SSE.

## (b) Distance-gated ens/zoo weight
d_g is the Mahalanobis distance of the day's domain-mean GFS from the fold's training days. There is one d for the (T, RH) group and one for the (U, V) group. A group is kept if |r| ≥ 0.2 on both folds with the same sign.

| corr(r_ens − r_zoo5, d) | V1 | VM | kept |
|---|---|---|---|
| RH_T | +0.133 | +0.737 | no |
| U_V | +0.284 | +0.484 | yes |

The U_V gate uses w_ens = w0 − κ·max(0, d − 1.5), with the zoo taking the rest and κ fitted leave-one-block-out over the 12 blocks:
- κ was 0.10–0.13 in every block (0.12 on all 12 blocks).
- Gain: **V1 +0.00036** (p5 −0.00002, 4/6 blocks) and VM +0.00007.
- **L94: no pass.**

A diagnostic run that also gates RH_T (outside the pre-registration) gives V1 −0.00008 and VM +0.00026.

Test days compared with all 123 training days (domain-mean GFS, daily):
- 15 of 33 test days fall outside the training min–max in at least one variable: RH 4, T 0, U 9, V 13.
- Test minus training mean: RH −13.9 (training sd 7.0), T −0.94 (0.77), U −0.78 (0.68), V −0.33 (0.22).
- (T, RH) distance: median 1.89; 23 days > 1.5; 8 days > the training 95th percentile (2.52); 4 days > the training maximum (3.38).
- (U, V) distance: median 1.64; 19 days > 1.5; 11 days > the training 95th percentile (2.54); 0 days > the training maximum (4.18).

## (c) Learning curve (diagnostic)
zoo5 was refitted on the last 24 / 47 / 70 / 94 V1 training days and scored on V1:

| N days | 24 | 47 | 70 | 94 |
|---|---|---|---|---|
| zoo5 alone | 0.39696 | 0.42110 | 0.43052 | 0.43593 |
| C17b analog with that zoo5 | 0.48908 | 0.49235 | 0.49371 | 0.49443 |

r_v = A_v + B_v/N, by least squares on the 4 points:
- zoo5 alone: A = (0.3809, 0.5009, 0.6003, 0.7241), B = (0.74, 0.45, 2.19, 1.59). Extrapolated gain from +25 % days (94 → 117.5): **+0.0026**. Infinite data: +0.013.
- In the blend: extrapolated gain from +25 % days: **+0.00036**. Infinite data: +0.0018. U and V carry most of it.
- The RH residual is the largest (rms 0.003): the 50 % fit scores better than the 75 % fit.

## Compute
| Kernel | Wall time | Notes |
|---|---|---|
| bh-t54-val-smoke | 2.8 min | 4 CPUs |
| bh-t54-val | 4.6 min | 4 CPUs, 1.1 GB peak RSS |

That is about 0.12 kernel-hours, or about 0.5 CPU-hours.
