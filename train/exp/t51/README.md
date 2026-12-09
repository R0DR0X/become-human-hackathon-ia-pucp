# T51: compact dual-grid net over a causal GLtau30 base (L88 GPU lever)

**Result: no pass.** In the C17b analog at equal member count, the 3-seed compact net N against the 3-seed matched
baseline Da gains **−0.00120 on V1** (p5 −0.00317) and **+0.00349 on VM** (p5 +0.00195). The bar is ≥ +0.0015 on
both folds with p5 > 0, so V1 fails. No full-data members and no candidate were built.

## Model (`compactnet.py`, 1,120,272 parameters, 84 of them in the discarded confidence head)

`compactnet.py` is derived from `train/exp/t46/dualnet.py`, which is not edited. It keeps Da's inputs and data
pipeline. These are the changes, all from L88:

1. **Channel-wise LayerNorm.** `LN2d` normalizes the channels of each pixel instead of using spatial GroupNorm. This is
   done in the fine U-Net and in the coarse encoder. The check confirms that GroupNorm removes a spatially constant
   shift and LN2d keeps it.
2. **FiLM conditioning.** The domain means of the coarse inputs (4 variables, divergence, vorticity and dew point at
   lags −2..2, plus the hour harmonics) go through an MLP. Each block gets a zero-initialized (γ, β), applied as
   h·(1+γ)+β.
3. **Target.** The target is (Y − base)/C, where the base is the causal GLtau30 ridge from `t51_base.py`. The 4
   channels (base − GFS)/C are also inputs.
4. **Loss.** Huber (δ = 1 in C units), plus a confidence head. The head is a softplus, trained with an L1 loss against
   |prediction − target| with the prediction detached, at weight 0.1. It is not used at inference.
5. **One trunk for all hours.** A single head covers all 24 hours, which are all in the loss, plus a rank-4 per-hour
   adapter W + U_h V_h with U zero-initialized.
6. **Same-hour day mixup.**
   - With p = 0.5, a row is mixed with a loss row from a different day at the same hour.
   - λ = max(l, 1−l), with l ~ Beta(0.2, 0.2).
   - The same hour means the same lead time inside each day's 00 UTC run, so no mix crosses the cold start.
   - 00 UTC rows are never mixed.
7. **Size and training.** Width 20, coarse encoder 32/48, 24 injected channels. Training is as Da: AdamW 1e-2,
   OneCycle lr 1e-3, 40 epochs, batch 32, input noise 0.05, EMA 0.999. The 00 UTC prediction comes from the model.

**Causal base (`t51_base.py`).**
- `gl_all` is `zoo.member`'s GLtau30 path, predicting every hour. It equals `zoo.member` on the scored hours (max |Δ| 0).
- Pre-registered blocks:
  - Block 0 is the first 14 training days. It has no base and is left out of the loss (336 rows on each fold).
  - The rest is split into blocks of about 14 days. Each block is predicted by a fit on strictly earlier days, and
    recency is counted from that fit's last day.
  - Validation and test rows use the fit on all of the fold's training rows.
- The base alone scores 0.41505 on V1 and 0.40048 on VM, at the scored validation hours.

## Runs (Colab T4; *plain* = the float16 scored-hour file, +h00 = with the 00 UTC model)

| Run | V1 s0 | V1 s1 | V1 s2 | VM s0 | VM s1 | VM s2 |
|---|---|---|---|---|---|---|
| Da plain (s0, s1 = T47 runs, s2 = this session) | 0.46304 | 0.46935 | 0.46709 | 0.41399 | 0.41392 | 0.41349 |
| N plain | 0.46450 | 0.46623 | 0.47001 | 0.43140 | 0.42908 | 0.43356 |
| C17b_Da_sK (slot 0.5 ens + 0.5 seed K) | 0.49459 | 0.49632 | 0.49532 | 0.44778 | 0.44782 | 0.44765 |
| C17b_N_sK | 0.49367 | 0.49417 | 0.49562 | 0.45122 | 0.45067 | 0.45223 |
| per-seed gain | −0.00092 | −0.00215 | +0.00031 | +0.00343 | +0.00285 | +0.00458 |

Run minutes:
- N: 6.2–6.3 (V1) and 4.2–4.3 (VM).
- Da s2: 12.1 (V1) and 9.5 (VM).
- These ran in 2 GPU streams.

## Evaluation (`t51_eval.py`, run on the VM; the protocol is T47's)

The blends are 3-seed means in the C17b slot (0.5 ens + 0.5 Y), with T41's per-variable weights and the C13h 00 UTC
alphas. The bootstrap is a paired day bootstrap: 10 days, 1e4 draws, seed 0.

Checks:
- C17b reproduces T41 within 3e-6 on V1 and 4e-6 on VM.
- The Gram-based and direct scores of C17b_N agree within 1e-8.
- The self-test (N := Da) gives every bar gain exactly 0.

| Comparison | V1 gain (p5) | VM gain (p5) | dr RH, T, U, V (V1 / VM) |
|---|---|---|---|
| **C17b_N − C17b_Da (bar)** | **−0.00120 (−0.00317)** | **+0.00349 (+0.00195)** | +.0092 −.0004 −.0004 −.0036 / −.0113 −.0073 +.0047 −.0001 |
| N + h00 − Da + h00 (alone) | +0.00337 (−0.00412) | +0.02589 (+0.01894) | +.0262 −.0166 −.0050 −.0181 / −.0495 −.0541 +.0089 −.0089 |
| C17b_Da − C17b | +0.00170 (+0.00056) | +0.00113 (+0.00015) | |
| C17b_N − C17b | +0.00049 (−0.00192) | +0.00462 (+0.00290) | |

V1 5-day blocks for the bar (1e-4): +35 −21 −32 −14 +2 −57. VM: −8 +20 +37 +21 +57 +60.

## Reading

- **May (VM) is fixed.**
  - Alone with h00, N beats Da by +0.026: RH r −0.050 and T r −0.054.
  - In the blend this is +0.0035, positive in 5 of 6 blocks and for every seed.
  - This is the May RH/T loss that sank T46/T47.
- **June (V1) loses RH.**
  - The blend's RH r rises by +0.009 (alone, by +0.026). V gains −0.0036 and T and U are flat.
  - The June GLtau30 base has RH 10.39, against the network's 9.2 for Da. N corrects only part of that gap: its RH is
    9.68–10.09.
- **Likely cause (not ablated).**
  - In training, the causal base extrapolates 1–14 days ahead. It scores 0.43–0.49 on the later blocks.
  - At validation, it extrapolates 1–30 days ahead and scores 0.415 on V1 and 0.400 on VM.
  - So the network learns to trust a base that is better in training than at validation. This is a milder form of
    T31's failure. In May, the base's error happens to be the one the network fixes; in June, the RH drift is not.
- **The pattern is the same as every late lever (L82):** one month gains, the other loses.

## Checks (`check_t51.py`, all PASS on the Colab VM)

- `unit` (12):
  - LN2d keeps a domain shift and GroupNorm removes it.
  - The parameter count is 1,120,272.
  - The output is zero at initialization.
  - The confidence head output is > 0.
  - The adapter separates hours only when U ≠ 0, and leaves the other hours unchanged.
  - FiLM is the identity at initialization and reacts to a domain-mean shift.
  - Mixup never mixes 00 UTC, and always pairs the same hour with a different day.
- `base` (6):
  - Causal fits on V1 and VM.
  - Block 0 is 14 days.
  - `gl_all` equals `zoo.member` on the scored hours, and it predicts the unscored hours.
- `smoke` (4): a 1-epoch run with 64 rows writes the float16 file of 232 rows, with block 0 dropped and mixup used.

## Compute

- **Colab T4:** one session, 04:36–05:18 UTC, about **0.7 GPU-hours** of wall time.
  - Checks and bases took 4.5 min.
  - The sweep took 27 min: 8 runs, 54 run-minutes in 2 streams.
  - The eval took 12 s.
- **Local:** no training or scoring. `pack_eval.py` averaged and sliced the fixed C17b members (ens, zoo5, LGBr, h00)
  into 46 MB for the upload. The raw files are 400 MB and the link is slow.

## Files

- **Code:** `train/exp/t51/`:
  - `compactnet.py`, `t51_base.py`, `check_t51.py`, `t51_eval.py`, `pack_eval.py`;
  - `colab_t51.sh`, `vm_pipeline.sh`, `t51.txt`;
  - `README.md`.
- **Outputs** (`train/exp/out/t51/`, git-ignored, 36 MB):
  - `T51{N,Da}_*` json and `_val_scored.npy`;
  - `glbase_{v1,vm}.json`;
  - `t51_eval{,_selftest}.{json,log}`;
  - the sweep, epochs and pipe logs.

```
bash train/exp/t51/colab_t51.sh start     # then: pack / poll / fetch / stop (launch only after a dropped connection)
```
