# T37: zoo expansion (new hour-local grouped ridge members) — no pass

Result: **no pre-registered combination passes** (bar: ≥ +0.0015 vs the C15c analog on both folds, bootstrap p05 > 0).
No full-data member fits and no C17 candidate were built.

```
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q -p no:cacheprovider train/exp/t37/test_t37.py   # 3 passed
OPENBLAS_NUM_THREADS=2 .venv/bin/python train/exp/t37/zoo37.py --fold V1 --check   # t29 HLb / HLd_tau30 reproduction
OPENBLAS_NUM_THREADS=1 .venv/bin/python train/exp/t37/zoo37.py --fold V1|VM        # 12 members, ~8.5 min, 0.94 GB
.venv/bin/python train/exp/t37/t37_eval.py --json train/exp/out/t37/t37_eval.json  # 18 s, 0.8 GB
.venv/bin/python train/exp/t37/t37_diag.py --json train/exp/out/t37/t37_diag.json  # zoo8-only weight bracket
```

## What was built

- `zoo37.py` extends `train/exp/t29/zoo.py` (imported, not edited): the same grouped hour-local ridge, solved
  from hour-of-day weighted moments (the row weight factorises into recency × hour kernel), with t29's exact row
  truncation (partly kept hours recomputed on the kept rows). About 10× faster than t29 (5–25 s per member, N7g
  160 s). `--check` reproduces t29 HLb and HLd_tau30 on V1: 99.995% of scored values equal after float16
  rounding, max difference one float16 step. `test_t37.py` checks the solver against a direct t29-style ridge
  (plain, recency with truncation, graded penalty, joint pixel block) and the humidity round trip.
- Pre-registered members (defaults 3×3 cells, lags −2..2, sig 2 h, lam 0.1): N7g (7×7, penalty lam·(1+ring²)),
  N5t30 (5×5, tau 30), S05 / S3 (sig 0.5 / 3), T15 / T60 (tau 15 / 60), RHtd / RHvp (RH in dew-point / vapour-
  pressure space, converted back with the member's predicted T, clipped), WTs (speed + flow-relative along/cross
  components of the 3×3 winds at lags −1..1), WTp (WTs + pixel-specific terrain block solved jointly per pixel:
  upslope speed, cross-slope speed, upslope × TPI from the static DEM), MD1 / MD3 (previous 1 / 1–3 UTC days'
  daily-mean GFS on the 3×3 cells, fallback toward lag 0). Definitions are in the `zoo37.py` docstring.
  Note: products of a wind feature with a per-pixel terrain constant (S·slope, S·sin/cos aspect, S·TPI) are
  collinear with S inside a per-pixel model, so terrain enters WTp only through direction-dependent terms.
- No leakage: every fit uses only the fold's training rows (standardisation from the weighted moments of those rows);
  validation-period GFS (inputs) is used for lags and day means, never validation WRF.

## Results (fixed weights, C13h alphas, vs the C15c analog: V1 0.49301 / VM 0.44332)

| combination | V1 gain | V1 p05 | VM gain | VM p05 | pass |
|---|---|---|---|---|---|
| add_N7g | +0.00028 | +0.00012 | −0.00011 | −0.00030 | no |
| add_N5t30 | +0.00052 | +0.00027 | −0.00005 | −0.00025 | no |
| add_S05 | +0.00000 | −0.00028 | −0.00013 | −0.00033 | no |
| add_S3 | −0.00020 | −0.00026 | −0.00011 | −0.00019 | no |
| add_T15 | +0.00023 | −0.00001 | +0.00019 | +0.00004 | no |
| add_T60 | −0.00001 | −0.00008 | −0.00006 | −0.00013 | no |
| add_RHtd | −0.00014 | −0.00024 | −0.00025 | −0.00035 | no |
| add_RHvp | −0.00007 | −0.00015 | −0.00019 | −0.00027 | no |
| add_WTs | +0.00014 | +0.00005 | +0.00003 | −0.00008 | no |
| add_WTp | +0.00015 | +0.00006 | +0.00004 | −0.00007 | no |
| add_MD1 | −0.00003 | −0.00022 | +0.00018 | +0.00002 | no |
| add_MD3 | −0.00015 | −0.00034 | −0.00016 | −0.00040 | no |
| all (zoo20), wz 0.30 | −0.00026 | −0.00073 | −0.00186 | −0.00230 | no |
| all (zoo20), wz 0.35 | +0.00037 | +0.00011 | −0.00024 | −0.00059 | no |
| all (zoo20), wz 0.45 | +0.00030 | −0.00060 | +0.00174 | +0.00085 | no |

Per-variable gains, 00 UTC / other-hours split, bootstrap mean / P>0 and 5-day blocks are in `out/t37/t37_eval.json`
(printed in `t37_eval.log`). Diagnostic (`t37_diag.json`): the VM +0.0017 of all_w0.45 is the weight shift —
zoo8 alone at wz 0.45 gives +0.00014 / +0.00245, so the new members are worth +0.00016 / −0.00071 at that weight.
At equal weight the new members add +0.0002 to +0.0005 on V1 and ≈ 0 or negative on VM: the zoo is saturated.

## Outputs (`train/exp/out/t37/`, git-ignored, 106 MB)

`m_<member>_{V1,VM}.npy` (float16, scored hours only, time order), `zoo37_{V1,VM}.json/.log`, `zoo37_V1_check.json`
(t29 reproduction; `_hourtrunc` is the first, hour-level truncation version), `t37_eval.json/.log`,
`t37_eval_coef.npz`, `t37_diag.json/.log`.
