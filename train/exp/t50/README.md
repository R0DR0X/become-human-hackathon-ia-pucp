# T50 · CPU levers of L88 on private Kaggle CPU kernels (S20, S24, S25)

All fitting and scoring ran in private Kaggle CPU kernels. This PC only edited code, pushed kernels and downloaded
JSON and log files.

## Files
- `t50_lib.py`: levers (a) censored-normal RH mean, (b) terrain-aware Max-and-Smooth of the zoo slopes, (c) minimax-regret + shrinkage weights, and scoring helpers.
- `t50_val.py`: kernel `bh-t50-val`. Runs every lever and combination on V1 (June) and VM (May) against the C17b analog.
- `t50_test.py`: kernel `bh-t50-test`. Computes the test components (ens20 from bh-weights, zoo5 b0..b4, RFF, LGBr, PFN, h00, sigma). They stay on Kaggle.
- `t50_build.py`: kernel `bh-t50-build`. Builds zipped candidates for the variants that passed. **Not run, because no variant passed.**
- `kaggle_t50.sh`: push, status and fetch helper (`val | test | build | status <slug> | fetch <slug>`; `SMOKE=3` runs a smoke version).
- `upload_v1members.sh`: uploads the private dataset `bh-t50-v1members` (8 V1 U-Net validation files byte for byte; v2 adds B_lag5_bias and E_lag7_bias, because the bh-sweep1 copies differ from the files the C17b analog used).
- `inputs_sha256.json`: sha256 of every member file. The kernels check each input against it.
- `out/bh-t50-val/out/t50_val.json`: all numbers. `out/bh-t50-val/out/t50_choice.json`: the settings, weights and k values.

## Checks
- The unsmoothed slopes of `member50` equal `zoo.member` exactly (max |diff| 0.0).
- REF (the C17b analog, rebuilt here with float32 zoo members) scores V1 0.49443 and VM 0.44692. That is +1.0e-5 and +1.8e-5 vs t41_eval.json, which used float16 members.
- All 25 member inputs match their local sha256.

## Pre-registered protocol
- Bar: gain ≥ +0.001 on both folds vs REF, and paired day-bootstrap p5 > 0 on both (10 days, 1e4 draws).
- Blocks: 5-day blocks of each fold, 6 + 6.
- (a) σ = k·s(p,h). s comes from the T45 causal zoo5 residuals, smoothed over 2 px and floored at 0.5. There are two scales: k0 at 00 UTC and k at 03–21 UTC. k is fitted on the other fold (V1 ← VM, VM ← V1) and, for the test, on V1 + VM.
- (b) Grid b1 (5×5, ℓ 1 px, hz 100 m), b2 (5×5, 2, 250), b3 (7×7, 2, 150), b4 (7×7, 3, 400). Smoothing stays within each GFS group. The setting is chosen by minimax regret over the 12 blocks.
- (c) Members are ens, zoo5, LGBr, PFN and RFF for RH and T, and ens, zoo5 and LGBr for U and V. The 00 UTC alphas are the C17b ones. Weights are shrunk halfway toward C17b. The primary protocol is leave-one-block-out (each block is scored with weights fitted on the other 11). In-sample and leave-one-fold-out are reported as information.
- Da (T47) is excluded: it has no test prediction and would need GPU training.

## Results (gain vs the C17b analog, day-bootstrap p5)

| Variant | V1 gain | V1 p5 | VM gain | VM p5 | Pass |
|---|---|---|---|---|---|
| A0: no pre-clip, hard clip (diagnostic) | −0.00007 | −0.00012 | −0.00003 | −0.00004 | no |
| A: censored mean (k 1.5 / 0.45, k0 0.1 / 0.0) | −0.00026 | −0.00071 | +0.00000 | −0.00001 | no |
| B: b1 (minimax choice) | +0.00003 | −0.00034 | −0.00021 | −0.00049 | no |
| B b2 / b3 / b4 | −0.0011 / −0.0013 / −0.0027 | | −0.0015 / −0.0016 / −0.0032 | | no |
| C, leave-one-block-out | +0.00033 | −0.00064 | +0.00504 | +0.00363 | no |
| C, in-sample | +0.00055 | −0.00036 | +0.00518 | +0.00370 | no |
| C, leave-one-fold-out | −0.00136 | −0.00266 | +0.00078 | +0.00041 | no |
| AB | −0.00024 | −0.00082 | −0.00021 | −0.00049 | no |
| AC, leave-one-block-out | +0.00019 | −0.00088 | +0.00499 | +0.00362 | no |
| BC, leave-one-block-out | +0.00070 | −0.00020 | +0.00519 | +0.00366 | no |
| ABC, leave-one-block-out | +0.00049 | −0.00054 | +0.00524 | +0.00371 | no |

**Nothing passes, so no C18 candidate was built.**

Reading:
- (a) Even at the best k, the censored mean changes RH SSE by less than 0.6 %. RH near 100 is rare in May and June.
- (b) Spatial pooling of the slopes removes signal. Only the lightest setting is neutral.
- (c) Repeats the L82 pattern. PFN and RFF fix May RH and T (VM r_RH −0.0117, r_T −0.0087), but in June RH gets worse (+0.0009) and only T improves (−0.0019).
