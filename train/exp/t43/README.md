# T43: cheap CPU levers from the Gemini triage (L78), measured against the C17b analog

T43 tests three levers. None of them passes the bar, so no C19 candidate was built.

- (a) The zoo refit without the 00 UTC cold start (`zoo43.py`).
- (b) A scale-separated shrink of the final prediction (`t43_lib.shrink`).
- (c) A supervised reduced-rank regression (RRR) member that reads the full 17×13 GFS grid (`rrr43.py`).

The reference is the C17b analog: V1 0.49442, VM 0.44690. It uses per-variable weights on [ens20, zoo5, LGBr] (RH
.55/.45/0, T .40/.45/.15, U .55/.30/.15, V .55/.35/.10), then the T25 00 UTC model with the C13h alphas, then the RH
clip. It is built with `t41_eval.materialize` and reproduces `out/t41/t41_eval.json` within 6e-9. Every variant changes
only the scored rows at 03..21 UTC. The bootstrap is the paired day bootstrap of `t25/fitter.py`: 10 days drawn without
replacement, 10,000 draws, seed 0. The pass bar is a gain of at least +0.0010 on both folds with p05 > 0 on both.

```
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python train/exp/t43/zoo43.py --fold V1   # 4.7 min, 2.2 GB
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python train/exp/t43/zoo43.py --fold VM   # 3.7 min, 2.2 GB
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python train/exp/t43/rrr43.py --fold V1   # 1.3 min, 1.0 GB
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python train/exp/t43/rrr43.py --fold VM   # 1.1 min, 0.9 GB
OPENBLAS_NUM_THREADS=2 .venv/bin/python train/exp/t43/t43_eval.py --part a --json train/exp/out/t43/t43_eval_a.json
OPENBLAS_NUM_THREADS=2 .venv/bin/python train/exp/t43/t43_eval.py --part b --json train/exp/out/t43/t43_eval_b.json
OPENBLAS_NUM_THREADS=2 .venv/bin/python train/exp/t43/t43_eval.py --part c --json train/exp/out/t43/t43_eval_c.json
```

Each `t43_eval.py` run takes about 7 s and 0.6 GB. The total is about 11 CPU minutes on 2 BLAS threads, with a peak of
2.2 GB, and no GPU.

## (a) Zoo without the cold start

The fits of hours 03..21 use the non-circular distance |hour − h|. Variant a1 drops the 00 UTC rows; variant a2 drops
the 00 and 01 UTC rows. The 00 UTC predictions stay the t29 ones. Each refit has a built-in check: where neither
weighting reaches the dropped rows (a1 at 09, 12 and 15 UTC; a2 at 12 and 15 UTC), the refit equals
`out/t29/m_*` exactly after float16 rounding (difference 0.0 for all 6 members on both folds). GLtau30 is not
hour-local, so zoo5 keeps it as it is. In a1g and a2g it is refitted without the same rows, as a diagnostic.

| Variant | V1 | gain | boot mean | p05 | P>0 | VM | gain | boot mean | p05 | P>0 | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C17b analog | 0.49442 | | | | | 0.44690 | | | | | |
| zoo5 a1 | 0.49466 | +0.00025 | +0.00025 | +0.00006 | 0.986 | 0.44737 | +0.00046 | +0.00046 | +0.00027 | 1.000 | no |
| zoo5 a2 | 0.49463 | +0.00021 | +0.00021 | −0.00004 | 0.915 | 0.44738 | +0.00047 | +0.00047 | +0.00023 | 1.000 | no |
| zoo5 a1g (diagnostic) | 0.49465 | +0.00024 | +0.00024 | +0.00003 | 0.971 | 0.44747 | +0.00056 | +0.00056 | +0.00036 | 1.000 | no |
| zoo5 a2g (diagnostic) | 0.49462 | +0.00020 | +0.00020 | −0.00008 | 0.883 | 0.44741 | +0.00051 | +0.00051 | +0.00027 | 1.000 | no |
| zoo8 original, zoo slot | 0.49379 | −0.00063 | −0.00063 | −0.00102 | 0.002 | 0.44632 | −0.00059 | −0.00059 | −0.00083 | 0.000 | no |
| zoo8 a1 | 0.49399 | −0.00043 | −0.00043 | −0.00087 | 0.054 | 0.44665 | −0.00026 | −0.00026 | −0.00058 | 0.093 | no |
| zoo8 a2 | 0.49396 | −0.00045 | −0.00045 | −0.00094 | 0.061 | 0.44665 | −0.00026 | −0.00026 | −0.00060 | 0.103 | no |

Against the original zoo8, zoo8 a1 gains +0.00020 on V1 (p05 +0.00005) and +0.00033 on VM (p05 +0.00016). zoo8 a2
gains +0.00017 on V1 (p05 −0.00004) and +0.00033 on VM.

r = RMSE / C per variable, in the order RH, T, U, V:

| Variant | V1 | VM |
|---|---|---|
| C17b analog | 0.34339, 0.40440, 0.58135, 0.69319 | 0.37972, 0.46281, 0.63509, 0.73476 |
| a1 | 0.34351, 0.40386, 0.58104, 0.69293 | 0.37915, 0.46135, 0.63521, 0.73481 |
| a2 | 0.34392, 0.40393, 0.58076, 0.69287 | 0.37929, 0.46144, 0.63513, 0.73463 |

a1 gains over the analog in every 5-day block:

- V1: +0.0004, +0.0000, +0.0004, +0.0004, +0.0001, +0.0001
- VM: +0.0003, +0.0006, +0.0005, +0.0008, +0.0004, +0.0003

Removing the cold start is real and consistent, and most of the gain is in T. But it is worth about a quarter of the bar
on V1. It does not pass.

## (b) Scale-separated shrink

The fold's own training-row predictions of the U-Nets do not exist, so M is the held-out period's per-(hour, pixel) mean
of the prediction itself. This uses no labels. The output is M + coarse + γ_v · fine, where coarse is a 2-D Gaussian
filter of the anomaly with scipy's `reflect` edges. γ_v is picked per variable on the other fold from {0.6, 0.7, 0.8,
0.9}.

| Variant | γ used on V1 (from VM) | V1 gain | p05 | γ used on VM (from V1) | VM gain | p05 | pass |
|---|---|---|---|---|---|---|---|
| σ 1.5 | 0.9, 0.9, 0.9, 0.9 | −0.00040 | −0.00072 | 0.9, 0.7, 0.9, 0.9 | +0.00002 | −0.00014 | no |
| σ 2.5 | 0.9, 0.9, 0.9, 0.9 | −0.00059 | −0.00106 | 0.9, 0.8, 0.9, 0.9 | −0.00001 | −0.00027 | no |
| σ 1.5, γ = 1 allowed | 0.9, 1, 1, 1 | −0.00038 | −0.00061 | 1, 0.7, 1, 1 | −0.00001 | −0.00004 | no |
| σ 2.5, γ = 1 allowed | 0.9, 1, 1, 1 | −0.00034 | −0.00056 | 1, 0.8, 1, 1 | −0.00004 | −0.00008 | no |

With a uniform γ, every value hurts on V1. The best is 0.9, at −0.00015 (σ 1.5) and −0.00039 (σ 2.5); 0.6 costs −0.0019
and −0.0041. On VM the best is +0.00002 (σ 1.5, γ 0.9). The two folds want opposite things for T: VM likes the shrink
(dr −0.0003) and V1 does not (dr +0.0013 at γ 0.7). The fine-scale day-to-day part of the blend is not noise to damp.
This agrees with T39: the blend is calibrated, and shrinking does not help.

## (c) RRR member from the full 17×13 grid

The design is the 4 variables × 221 cells × lags −1, 0, +1, which gives 2,652 standardised features. The target is
(Y − interpolated GFS) / C_v at 9,800 outputs. Hours use a non-circular sig of 1.5 h, recency uses tau 45 d, and the
00 UTC rows are excluded, as in a1. The member is a dual-form ridge followed by a rank-r truncation of the weighted fitted
values. λ is chosen on an expanding-window inner split inside the fold's training rows: V1 is fitted on Feb–Apr and
scored on May, and VM is fitted on Feb–Mar and scored on April. The chosen λ is 30 on V1 and 100 on VM, both inside the
grid. The rank barely matters at these λ.

Scores of the member alone at 03..21 UTC:

| Rank | V1 | VM |
|---|---|---|
| r15 | 0.412 | 0.367 |
| r25 | 0.413 | 0.368 |
| r40 | 0.414 | 0.368 |

For comparison, zoo5 alone scores 0.436 on V1 and 0.405 on VM over all scored hours.

The VM run's alone scores equal V1's inner-split scores at λ 100. Both are the same fit, scored on May, so this
cross-checks the code.

| Variant | V1 gain | boot mean | p05 | P>0 | VM gain | boot mean | p05 | P>0 | pass |
|---|---|---|---|---|---|---|---|---|---|
| add r15 (6th zoo member) | −0.00067 | −0.00066 | −0.00110 | 0.005 | −0.00194 | −0.00193 | −0.00234 | 0.000 | no |
| add r25 | −0.00064 | −0.00064 | −0.00108 | 0.009 | −0.00195 | −0.00194 | −0.00235 | 0.000 | no |
| add r40 | −0.00062 | −0.00061 | −0.00105 | 0.011 | −0.00193 | −0.00192 | −0.00232 | 0.000 | no |
| sep r15 (0.10 from ens) | −0.00054 | −0.00054 | −0.00126 | 0.108 | +0.00024 | +0.00024 | −0.00025 | 0.792 | no |
| sep r25 | −0.00050 | −0.00050 | −0.00124 | 0.129 | +0.00023 | +0.00023 | −0.00024 | 0.786 | no |
| sep r40 | −0.00047 | −0.00047 | −0.00121 | 0.148 | +0.00025 | +0.00025 | −0.00022 | 0.804 | no |

Change in r for sep r40, in the order RH, T, U, V:

- V1: +0.0015, +0.0011, −0.0008, +0.0000
- VM: −0.0016, −0.0004, +0.0012, −0.0002

Inside the zoo (add r15) the member hurts RH and T: dr +0.0002 and +0.0016 on V1, +0.0034 and +0.0042 on VM. The domain-wide linear map does not add
information the local ridges lack. This repeats the T30 result (whole-domain PCs) with a supervised basis.

## Combination and candidates

No lever passes, so no combination was evaluated and no C19 candidate or full-data refit was built. The only lever that
helps on both folds is a1, at +0.00025 / +0.00046 with p05 > 0. It is too small for the +0.001 bar.

## Outputs (`train/exp/out/t43/`, git-ignored, 132 MB)

- `zoo43_{V1,VM}.npz` (56 MB each): the 03..21 UTC rows of every member and mode, float16.
- `zoo43_*.json`: timings, fitting-row counts and the reproduction checks.
- `rrr43_{V1,VM}.npz` (12 MB each) and `rrr43_*.json`: the inner-split λ table and the alone scores.
- `t43_eval_{a,b,c}.json` and `.log`: every variant with its per-variable r and dr, bootstrap and 5-day blocks.
- `*.time`: `/usr/bin/time -v` output for each run.
