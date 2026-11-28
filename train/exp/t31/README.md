# T31: a U-Net that corrects the hour-local ridge zoo (zoo8) instead of GFS + bias

Result: **no pass.** Blended as C15a, the zoo-based U-Net loses **−0.0361 on V1** and **−0.0072 on VM** against the
matched default U-Net. The bar was ≥ +0.003 on both folds.

## Pipeline

```
bash train/exp/t31/kaggle_t31.sh push V1|VM|full      # private Kaggle CPU kernels bh-t31-zoo-{v1,vm,full}, no GPU
bash train/exp/t31/kaggle_t31.sh wait V1|VM|full      # copies only the json + log into train/exp/out/t31/
OLD=<dir with git show HEAD: unet.py + common.py> bash train/exp/t31/colab_t31.sh train/exp/t31/t31.txt   # Colab T4
.venv/bin/python train/exp/t31/t31_eval.py --json train/exp/out/t31/t31_eval.json
```

- `zoo_oof.py` builds the base. It runs every zoo member from `t29/zoo.py` with the existing code, setting
  `zoo.SCORED = range(24)`. Each hour-local member is then fitted at all 24 hours. That is the same fit, evaluated at 16
  more hours.
- The base is out of fold for every training hour, using 5 contiguous date blocks. The blocks are built the same way as
  in `t23/ridge_oof.py`, so the FBn3 member uses the same blocks.
  - Held-out hours and the test come from the zoo fitted on the context's own training rows.
  - The output stores `D = zoo8 − gfs_to_wrf(X)` as float16, so T keeps about 0.01 K precision.
- **Why all 24 hours rather than scored hours only:**
  - The U-Net trains on all 24 hours. Training on scored hours only would cut its samples to a third.
  - It would also change the model being compared, so it would no longer be matched to the default twins.
  - The extra cost was small: 20–44 CPU-minutes per context, spread over 4 workers.
- `check_hours.py` confirms that fitting at every hour leaves the scored-hour predictions unchanged. For HLf_lag0,
  GLtau30 and HLa, the scored hours equal T29's `m_*_V1.npy` after float16 rounding (100% equal).
- `unet.py --base-npz <npz>` (opt-in) uses base = GFS + D. The target becomes Y − base and the output base + residual.
  The inputs are unchanged. The flag cannot be combined with `--xbias` or `--thermo`.

## Checks

- **Held-out zoo8 matches T29.** At the scored hours, the held-out zoo8 of every context has the same sha256 as T29's
  `zoo8_V1.npy`, `zoo8_VM.npy` and `zoo8_full_test.npy` (bitwise; `out/t31/t29_ref_hashes.json`).
- **FBn3 matches T23.** The FBn3oof files the kernels rebuilt have the same sha256 as T23's.
- **The default path is unchanged.** `proof_default.sh` ran on the Colab CPU and wrote `out/t31/proof/proof.json`:
  - `t10_check`: all 17 fields identical.
  - 1-epoch runs: val and test `.npy` byte-identical (`405dc1e5…` / `99331ec0…`, the same hashes as T23's proof).
  - The `state_dict` is identical.
  - The json is identical apart from minutes, `--out` and the new `base_npz` argument.

## Scores

Both models are W64 / lr 1e-3 / 40 epochs, as T23, with 2 seeds each, trained in the same Colab session. Blends use
the C13h alphas of the 00 UTC model. Each cell gives the score followed by RMSE for RH / T / U / V.

| | V1 | VM |
|---|---|---|
| zoo8 base alone (plain) | 0.4363 (9.82 / 1.041 / 1.666 / 1.547) | 0.4054 (9.58 / 1.094 / 1.851 / 1.627) |
| Z = new model alone (plain) | 0.4111 (11.17 / 0.949 / 1.757 / 1.668) | 0.4230 (9.49 / 0.977 / 1.829 / 1.623) |
| B = matched baseline alone (plain) | 0.4669 (9.19 / 0.915 / 1.623 / 1.504) | 0.4175 (10.53 / 1.077 / 1.710 / 1.575) |
| Z alone + 00 UTC model | 0.4237 | 0.4337 |
| B alone + 00 UTC model | 0.4687 | 0.4189 |
| **B blended as C15a** (0.60 B + 0.40 zoo8 + 00 UTC model) | **0.4901** (8.79 / 0.851 / 1.564 / 1.455) | **0.4428** (9.70 / 0.981 / 1.700 / 1.538) |
| **Z blended as C15a** | **0.4541** (10.17 / 0.871 / 1.653 / 1.553) | **0.4356** (9.33 / 0.940 / 1.802 / 1.591) |
| Gain, Z_C15a − B_C15a (bar) | **−0.0361** (p5 −0.0439; every 5-day block negative) | **−0.0072** (p5 −0.0113; every block negative) |

Diagnostic rows, all in `t31_eval.json`:

- **Adding a 2-seed member to the ens20-analog C15a** (0.40 ens + 0.20 net + 0.40 zoo8): Z gives −0.0039 on V1 and
  +0.0043 on VM.
- **The same with B:** −0.0005 on V1 and +0.0005 on VM.

## Why it fails

- **It overfits on V1.** The validation score of Z on V1 peaks at epoch 15 (0.4406) and falls to 0.401 by epoch 40.
  B improves until the end (0.463). Even with oracle early stopping, Z stays below B.
- **The RH corrections are large and biased in June.** Z's correction to zoo8 on V1 has an RMS of 4.96 RH and a mean
  of −1.31. Z's RH bias in June is −4.09, against −2.78 for zoo8 and −0.26 for B.
- **The base is easier inside the training period than outside it.** The out-of-fold base scores 0.468 on V1's
  training rows but 0.436 on June. The residual the network learns is not the residual it meets in June, and the
  out-of-fold estimate interpolates between dates while June is an extrapolation.
- **On VM it helps RH and T but hurts the wind.** Against B, RH RMSE falls by 1.04 and T by 0.10, while U rises by 0.12
  and V by 0.05.
- **Its error is close to zoo8's.** Blending it with zoo8 again adds little and keeps the wind loss.

## Compute

- **Kaggle CPU:** 3 private kernels, 4 vCPU each, no GPU. Wall time was 6.3 + 9.3 + 13.0 min, about 29 min in total
  (about 92 CPU-minutes of zoo fits plus about 4 min of FBn3 refits).
- **Colab T4:** one session, about 0.85 h, covering the 8 runs (about 43 GPU-minutes) and the CPU proof.
- **Local:** about 8 min of CPU, peak RSS 2.8 GB.

## Files

- **Code:** `train/exp/t31/{zoo_oof.py, check_hours.py, kaggle_t31.sh, colab_t31.sh, proof_default.sh, t31.txt,
  t31_eval.py}`, plus `unet.py --base-npz`.
- **Outputs** (`train/exp/out/t31/`, git-ignored):
  - `T31{Z,B}_{v1,vm}_s{0,1}.{json,_val.npy}`
  - `zoo8oof_{v1,vm,full}.json`, `ridge_oof_*_kaggle.json`, the Kaggle logs
  - `proof/`, `colab_sweep_log.txt`, `t29_ref_hashes.json`, `t31_eval.json`
- **The base arrays** (`zoo8oof_{v1,vm,full}.npz`, about 70 MB each) stay as outputs of the private kernels
  `bh-t31-zoo-{v1,vm,full}`. Download them with
  `kaggle kernels output rodrigopiantoanton/bh-t31-zoo-<tag> --file-pattern 'zoo8oof_.*'`.
