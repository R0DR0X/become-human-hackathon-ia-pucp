# T52: full-data Da and candidate C18a (S20, S25, S28)

**Result:** C18a was built and has not been submitted (S28: the user decides).

- C18a is C17b with one change. Its U-Net slot is 0.5 ens20 + 0.5 × the mean of 3 full-data Da seeds.
- Everything else is the same: zoo5, LGBr, the per-variable weights, the 00 UTC model and its alphas.
- All training and building ran on private Kaggle kernels. This PC only pushed kernels and downloaded JSON, logs and
  the zipped candidate.

## Kernels

| Kernel | Type | What it did | Wall time |
|---|---|---|---|
| `bh-t52-da` | GPU, 2× T4, no internet | `dualnet.py --single-head --split full`, seeds 0, 1, 2, as 3 concurrent processes (s0 and s2 on GPU 0, s1 on GPU 1) | 16.1 min (06:55–07:12 UTC), about 0.27 session-hours, 0.54 T4-hours |
| `bh-t52-build-smoke` | CPU | Code-path check: 1 U-Net, with DA := ENS | 9.6 min |
| `bh-t52-build` | CPU | Rebuilds C17b and builds C18a | 31.3 min |
| dataset `bh-t52-c17bref` | private | `train/exp/out/cands/C17b.zip` (sha256 aa105b39…). Kaggle extracted it; the kernel checked the CSV against d88716f0… | n/a |

`dualnet.py` was uploaded byte for byte (sha256 21fbdd4a…, the T47 version at git HEAD) and was not edited.

## Da (full data)

Each seed ran the T47 Da settings with `--split full` instead of `--light`:
- W64, wc 48, cc 32, lags −2..2, 40 epochs, batch 32;
- lr 1e-3, wd 1e-2, dropout 0.1, noise 0.05, EMA 0.999.

| Seed | Status | Loss rows | Params | Final train loss | Run min | `.pt` |
|---|---|---|---|---|---|---|
| s0 | exit 0 | 2935 (all hours) | 8,770,260 | 0.05998 | 15.8 | 35.1 MB |
| s1 | exit 0 | 2935 | 8,770,260 | 0.06078 | 7.5 | 35.1 MB |
| s2 | exit 0 | 2935 | 8,770,260 | 0.05994 | 15.8 | 35.1 MB |

The outputs stay in the kernel output `bh-t52-da`: `T52Da_full_s{0,1,2}_test_scored.npy` (float16) and the `.pt` files.

Test diagnostics over the scored hours, as mean |·| for RH, T, U, V:
- seed vs 3-seed mean: 1.57, 0.150, 0.250, 0.227;
- 3-seed Da mean vs ens20: 1.69, 0.158, 0.256, 0.235.

## Build (`t52_build.py`)

1. The build runs the code cells of `train/submission_notebook.ipynb` in predict mode with TARGET C17b, up to (not
   including) the assembly cell. This is the pipeline that reproduced C17b in `bh-t48-predict-cpu` (L84).
2. Then it calls `R.assemble_coef` with the stored C17b coefficients twice, once with `[ENS, ZOO5, LGBR]` and once
   with `[0.5 ENS + 0.5 DA, ZOO5, LGBR]`.
3. The smoke run with DA := ENS gave C18a byte-identical to C17b (the same csv sha256). So the slot path adds nothing
   else.

**C17b reproduction** (the rebuilt C17b against `train/exp/out/cands/C17b.csv`):

| | RH | T | U | V |
|---|---|---|---|---|
| max \|Δ\| | 0.009 | 0.010 | 0.003 | 0.002 |
| mean \|Δ\| | 0.00076 | 0.000085 | 0.000072 | 0.000060 |

These are the same maxima as L84: one float16 step of the U-Nets.

**C18a − C17b** (against the rebuilt C17b; against C17b.csv the values agree to 1e-4):

| | RH | T | U | V |
|---|---|---|---|---|
| mean \|Δ\| | 0.4500 | 0.0296 | 0.0673 | 0.0624 |
| max \|Δ\| | 5.447 | 0.559 | 3.732 | 1.927 |

**Sanity checks on C18a.**
- All values are finite and none are NaN.
- RH is within [0, 100].
- Columns, ids and the row count (646,800) equal `sample_submission.csv`.
- Means are RH 55.047, T 282.023, U −1.0757, V −0.5733. For C17b they are 55.091, 282.021, −1.0722, −0.5717.

## Candidate

- File: `train/exp/t52/out/bh-t52-build/out/C18a.zip` (arcname `C18a.csv`). The parent copies it to
  `train/exp/out/cands/`.
- zip sha256 `7af9ef7824f8b36231b10a9629b7fe808d345699bd2475a4eee81034f28be094`.
- csv sha256 `d679ae6dc026182e314a43806e5178ef07be654aab1c10951416b9366501d931`.
- Description (`C18a.txt`): C17b with the U-Net slot = 0.5 ens20 + 0.5 mean of 3 full-data Da (dualnet
  `--single-head`, seeds 0–2); everything else unchanged. Validation from the T51 3-seed Da analog: +0.00170 V1 /
  +0.00113 VM vs C17b.

## Commands

```
bash train/exp/t52/kaggle_t52.sh da                 # GPU kernel bh-t52-da
bash train/exp/t52/kaggle_t52.sh ref                # private dataset bh-t52-c17bref
bash train/exp/t52/kaggle_t52.sh build --smoke      # bh-t52-build-smoke
bash train/exp/t52/kaggle_t52.sh build              # bh-t52-build
bash train/exp/t52/kaggle_t52.sh status <slug>
bash train/exp/t52/kaggle_t52.sh fetch <slug> ['.*(\.json|\.log|\.txt|C18a\.zip)$']
```
