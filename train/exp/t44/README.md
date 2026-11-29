# T44: U-Net v2 ablations (recency, no 00/01 UTC in the loss, metric-aligned variable weights)

Result: **no pass.** None of the four variants beats the matched baseline in the C17b analog by the bar (≥ +0.0015 on
both folds with bootstrap p5 > 0). Every blended gain is within ±0.0008, the same size as the null control (two other
seeds of the unchanged U-Net: +0.0004 V1 / −0.0003 VM). No full-data members are needed.

## Flags (opt-in, `train/exp/unet.py`)

- `--recency-tau D --recency-floor F` (default 0 = off, F = 0.15):
  - Each training sample gets the loss weight max(F, exp(−age / D)).
  - age = days before the context's last training day (V1: 2024-05-30, VM: 2024-04-30, full: the last training day).
  - The per-(hour, cell) bias of `--target bias` is computed with the same weights. That bias feeds both the base and
    the bias input channel.
  - Needs `--target bias`. With D = 45 and F = 0.15 the effective number of days is 67.6 of 94 (V1) and 52.8 of 64 (VM).
- `--skip-hours 0,1`:
  - Samples at these hours are removed from the training index list, so they are never training targets.
  - They remain inputs: lags and the bias channel are unchanged.
  - OneCycle steps follow the smaller row count (V1: 2,051 of 2,239 rows).
- `--var-weights a,b,c,d`:
  - Fixed weights multiply the per-variable MSE of unet.py's C-normalised residual. They are normalised to mean 1.
  - That loss is already Σ MSE_v / C_v², so the multiplier 1/r_v gives the requested metric-aligned weight
    1/(C_v² r_v) on the raw MSE.
  - Run M used r = (.343, .408, .581, .694) from L77 / C17b on V1, which gives `--var-weights 1.3674,1.1495,0.8073,0.6758`.
  - Passing 1/(C_v² r_v) itself as the multiplier would have weighted RH by about 1/C_RH² a second time.
  - Cannot be combined with `--metricloss`.

### Checks

- **Default path byte-identical.** `proof_default.sh` ran on the Colab VM's CPU and wrote `out/t44/proof/proof.json`:
  - `t10_check`: 17/17 fields identical.
  - 1-epoch val/test `.npy` identical (`405dc1e5…` / `99331ec0…`). These are the same hashes as the T23 and T31 proofs.
  - `state_dict` identical.
  - The json is identical apart from minutes, `--out` and the four new args.
  - A local `t10_check` (old vs new) also gave 17/17 identical, and every field equals T31's proof.
- **The flags do what they say.** `check_flags.py` recomputes each effect independently on CPU and passes 15/15 checks:
  - recency weights; the weighted bias, base and bias channel;
  - skipped rows, unchanged lag indices (the skipped hours still serve as lags) and OneCycle steps;
  - the weighted first loss;
  - the default state;
  - 6 argument errors.
  - RED: before the edit, all 6 error checks failed and the flag run stopped with "unrecognized arguments".

```
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 python train/exp/t44/check_flags.py train/exp/unet.py <tmpdir>   # 2 min, 2.8 GB
OLD=<dir with HEAD exp/unet.py + common.py> STREAMS=2 bash train/exp/t44/colab_t44.sh train/exp/t44/t44.txt
OPENBLAS_NUM_THREADS=2 python train/exp/t44/t44_eval.py --json train/exp/out/t44/t44_eval.json     # 6 s, 0.4 GB
python train/exp/t44/t44_eval.py --json <tmp>.json --self-test      # every variant := B, all gains exactly 0
```

## Runs

- **Config:** W64 / lr 1e-3 / 40 epochs / lags −2..2 / `--target bias` / `--light`, seeds 0 and 1.
- **Matched baseline B:** T31's `T31B_{v1,vm}_s{0,1}`, reused. Config and seeds match exactly, and `unet.py` and
  `common.py` are unchanged since T31 (3a0ddfe).
- **N:** a null control, the default unet.py with seeds 2 and 3.
- **Columns:**
  - *plain*: the scored hours of the float16 val file, RH clipped. This is 0.0003 below the json's `val_score`, which
    was scored before the float16 cast.
  - *+h00*: the 00 UTC model with the C13h alphas.

| Run | V1 s0 plain / +h00 | V1 s1 | VM s0 | VM s1 |
|---|---|---|---|---|
| B (T31B) | 0.46233 / 0.46402 | 0.45777 / 0.46010 | 0.41288 / 0.41435 | 0.41667 / 0.41812 |
| R | 0.45779 / 0.45951 | 0.45690 / 0.45865 | 0.41928 / 0.42055 | 0.41731 / 0.41877 |
| H | 0.44834 / 0.46401 | 0.44222 / 0.45991 | 0.40850 / 0.41348 | 0.40745 / 0.41241 |
| M | 0.45910 / 0.46094 | 0.45882 / 0.46100 | 0.41205 / 0.41358 | 0.41407 / 0.41570 |
| RHM | 0.44873 / 0.45913 | 0.44630 / 0.45877 | 0.41189 / 0.41572 | 0.41495 / 0.41929 |
| N (s2, s3) | 0.45869 / 0.46055 | 0.46160 / 0.46373 | 0.41208 / 0.41370 | 0.41313 / 0.41487 |

## Evaluation (2-seed means, `out/t44/t44_eval.json`)

**Method:**

- C17b analog weights per variable on [U-Net slot, zoo5, LGBr], then the 00 UTC model.
- The U-Net slot is 0.5 ens20 analog + 0.5 Y, where Y is a variant, B or N. Every row therefore has the same member
  count.
- The C17b analog itself reproduces T41 within 4e-6 (V1 0.49442, VM 0.44690). A Gram score and a materialised blend
  agree within 1e-8.
- **Bootstrap:** paired, 10 days drawn without replacement, 10,000 draws, seed 0.

**Primary comparison: C17b_X − C17b_B.** C17b_B scores 0.49369 on V1 and 0.44754 on VM.

| Variant | V1 gain (p5) | VM gain (p5) | V1 5-day blocks | VM 5-day blocks | Pass |
|---|---|---|---|---|---|
| R | −0.00050 (−0.00188) | +0.00067 (+0.00028) | −16 −9 −23 +18 +10 −17 | +8 +6 +10 +8 +3 +5 | no |
| H | +0.00016 (−0.00062) | −0.00035 (−0.00076) | −2 +11 −5 +11 −9 +4 | −2 −3 −4 +1 −5 −5 | no |
| M | −0.00007 (−0.00080) | −0.00031 (−0.00064) | −8 −5 +5 +2 +5 −3 | −3 +5 −4 −8 −2 −5 | no |
| RHM | −0.00077 (−0.00207) | +0.00035 (−0.00007) | −23 −9 −11 +11 −5 −13 | 0 +9 +8 +3 +5 −4 | no |
| N (null) | +0.00037 (−0.00062) | −0.00027 (−0.00054) | −13 +3 −8 +24 +8 +6 | −1 +1 −8 −4 0 −4 | |

Block gains are in units of 1e-4.

**Each variant alone against B.** Each cell gives the gain with p5 in brackets.

| Variant | V1 plain | VM plain | V1 + h00 | VM + h00 |
|---|---|---|---|---|
| R | −0.0026 (−0.0084) | **+0.0034** (+0.0019) | −0.0029 (−0.0087) | **+0.0033** (+0.0018) |
| H | −0.0149 (−0.0186) | −0.0071 (−0.0088) | −0.0008 (−0.0041) | −0.0038 (−0.0054) |
| M | −0.0011 (−0.0039) | −0.0017 (−0.0030) | −0.0011 (−0.0039) | −0.0016 (−0.0029) |
| RHM | −0.0127 (−0.0176) | −0.0013 (−0.0031) | −0.0039 (−0.0090) | +0.0010 (−0.0007) |
| N (null) | +0.0006 (−0.0031) | −0.0019 (−0.0028) | +0.0005 (−0.0032) | −0.0017 (−0.0026) |

## Reading

- **R (recency):**
  - Alone, it helps May (VM) in every block: RH, T, U and V all improve, T by r −0.0076. The VM U-Nets carry the
    period-mean drift T39 measured.
  - It hurts June (V1): U r +0.0057 and V r +0.0043, with blocks from −0.013 to +0.006.
  - Inside C17b, zoo5 (which already holds two recency members) absorbs most of the VM gain, so +0.0034 alone becomes
    +0.0007 blended.
  - The V1 loss survives the blend (−0.0005). Recency does not transfer across folds, the same pattern as `--xbias` in L39.
- **H (00/01 UTC out of the loss):**
  - The 00 UTC frames become poor, which is why the plain score is −0.015 on V1.
  - The other hours gain +0.0003 on V1 and lose −0.0037 on VM, and RH and T get worse on VM.
  - With the 00 UTC model, the members still carry 44% of RH at 00 UTC. That share costs −0.0003 in the V1 blend.
  - The cold-start frames seem to act as useful extra samples for the U-Net rather than as contamination.
- **M (metric weights):**
  - It moves error from RH to the wind as intended: on V1, RH r −0.0047, U +0.0075, V +0.0023.
  - Net: −0.0011 V1 / −0.0017 VM alone and ≈ 0 blended.
  - In r units the wind loss is larger than the RH gain, so the trade does not pay.
- **RHM:** no better than its parts, with the V1 loss of R.
- **Null control:** the spread of N against B (±0.0004 blended, ±0.002 alone) is as large as every blended variant
  effect except R's opposite-sign pair.

## Compute

- **Colab T4:** one session, 03:43–05:25 UTC, about **1.7 GPU-hours** of wall time.
  - 20 runs, 178 run-minutes in 2 parallel streams.
  - The CPU proof ran alongside and slowed the first runs.
  - Kaggle was used only to download the competition data onto the VM, with the token deleted right after.
- **Local CPU, 2 threads:**
  - `check_flags.py`: 2 min, 2.8 GB peak.
  - `t10_check`: about 2 min.
  - eval: 6 s, 0.4 GB.

## Files

- **Code:** `train/exp/t44/{check_flags.py, colab_t44.sh, colab_runner.sh, scored_only.py, proof_default.sh, t44.txt,
  t44_eval.py, README.md}`, plus the three flags in `train/exp/unet.py`.
- **Outputs** (`train/exp/out/t44/`, git-ignored, 89 MB):
  - `T44{R,H,M,RHM}_{v1,vm}_s{0,1}` and `T44B_{v1,vm}_s{2,3}`, each as `.json` + `_val_scored.npy` (float16, scored
    hours only).
  - `proof/`, `colab_sweep_log.txt`, `t44_eval.{json,log}`.
