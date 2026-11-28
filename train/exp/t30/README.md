# T30: CPU levers on top of C15a (domain-state zoo members, whole-day context second stage)

Result: **no variant passes** the bar of at least +0.0015 on both folds with a bootstrap p05 above 0. No C16
candidate was built.

```
OPENBLAS_NUM_THREADS=1 .venv/bin/python train/exp/t30/pcz.py  --fold V1|VM   # lever 1 members, 8-10 min, 1.35 GB
OPENBLAS_NUM_THREADS=1 .venv/bin/python train/exp/t30/ctx2.py --fold V1|VM   # lever 2 stage, 2-4 min, 1.4 GB
.venv/bin/python train/exp/t30/t30_eval.py --json train/exp/out/t30/t30_eval.json   # 10 s
.venv/bin/python train/exp/t30/t30_diag.py --json train/exp/out/t30/t30_diag.json   # port check, single-member scores
# only for a passing variant (not run): pcz.py/ctx2.py --fold full, then
.venv/bin/python train/exp/t30/t30_build.py --cand C16a=<variant>
```

## What was built

- **Lever 1 (`pcz.py`)** adds domain-state features to `zoo.member`. The extra features are the top-k whitened
  principal components of the whole-domain GFS state: 17×13×4 values at lags −2..2, so 4,420 values per row. They
  are standardised, and the PCA is fitted on the fold's training rows only. Every group gets these features, and they
  pass through the member's own weighted standardisation and penalty.
  - With k = 0 the code reproduces the t29 members exactly: 100% of scored values are equal after float16 rounding.
  - Pre-registered: bases HLb, HLd_tau30 and GLtau30, each with k = 10, 20 or 40.
- **Lever 2 (`ctx2.py`)** ports Fable's `s2lib.stage2` + `a3.py` `day8`. The features are day-level PCs of the
  same UTC day's GFS at 00, 03, …, 21 UTC (k = 20 or 40). The target is the out-of-fold FBn3 residual
  (`out/t23/FBn3oof_*`). The stage fits one ridge per target hour (±1 h), with λ per variable chosen by 5-block CV
  inside the training rows. The correction is added at c = 0.2 or 0.4 at hours other than 00.
- **Evaluation (`t30_eval.py`)** uses `fitter.fold_stats`, `evaluate` and `paired_day_bootstrap` (k = 10, 1e4 draws,
  seed 0). The reference is the C15a analog: 0.60 ens + 0.40 zoo8, then the 00 UTC model with the C13h alphas, then
  the RH clip. Its score matches the Gram evaluation and `t29_eval.json` to 6e-8.

## Main result (gain vs the C15a analog, V1 0.49308 / VM 0.44189)

These are the best rows. All 34 rows are in `out/t30/t30_eval.json`.

| variant | V1 gain (p5) | VM gain (p5) | pass |
|---|---|---|---|
| add_HLd_pc40 (zoo9) | +0.00026 (+0.00002) | −0.00048 (−0.00084) | no |
| add_GL_pc10 (zoo9) | +0.00002 (−0.00024) | +0.00060 (+0.00041) | no |
| rep_HLb_pc40 | +0.00019 (−0.00005) | −0.00065 (−0.00113) | no |
| add2_pc20 (zoo10) | −0.00007 | −0.00117 | no |
| rep3_pc40 | +0.00002 | −0.00224 | no |
| s2_pc40_c0.2 | +0.00029 (−0.00078) | +0.00020 (−0.00014) | no |
| s2_pc20_c0.4 | −0.00057 | −0.00046 | no |

Because nothing passed, the pre-registered lever-1 × lever-2 combinations were not formed.

## Diagnostics (`t30_diag.json`)

- **The lever-2 port is faithful.** On the old C13h analog, the same S gives the following:

  | setting | V1 | VM |
  |---|---|---|
  | pc20, c = 0.2 | +0.00115 | +0.00043 |
  | pc40, c = 0.4 | +0.00202 | +0.00136 |

  This is Fable's +0.001 to +0.002. On top of zoo8 the gain is gone, so the hour-local zoo already holds what the
  day context added.
- **Domain PCs make each member worse on its own, and more so as k grows.** In this table, b is the base member,
  each later column adds the domain PCs, and the 40 in "b+PC40" is the value of k.

  | member | b | b+PC10 | b+PC20 | b+PC40 |
  |---|---|---|---|---|
  | HLb, V1 | 0.4051 | 0.4025 | 0.3953 | 0.3813 |
  | HLb, VM | 0.3621 | 0.3479 | 0.3296 | 0.3110 |

  HLd and GL behave the same way. The shared features overfit the small hour-local sample; they do not reveal a
  hidden large-scale state.
