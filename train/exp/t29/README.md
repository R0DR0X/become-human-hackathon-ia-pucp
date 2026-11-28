# T29: hour-local ridge zoo (zoo8) and the C15 candidates

Port of the T28 reference (`train/exp/t28/gr_full.py`, Fable 5.2) into `zoo.py`, reproduction, fixed-weight validation
with the T25 fitter, and the zipped candidates.

```
OPENBLAS_NUM_THREADS=1 .venv/bin/python train/exp/t29/zoo.py --fold V1      # 19 min, peak RSS 2.2 GB
OPENBLAS_NUM_THREADS=1 .venv/bin/python train/exp/t29/zoo.py --fold VM      # 21 min
OPENBLAS_NUM_THREADS=1 .venv/bin/python train/exp/t29/zoo.py --fold full    # 12 min (fit on 2,935 h, predict test)
.venv/bin/python train/exp/t29/t29_eval.py --json train/exp/out/t29/t29_eval.json          # 4 s
.venv/bin/python train/exp/t29/t29_build.py --coef-npz train/exp/out/t29/t29_eval_coef.npz --names C15a C15b C15c C15d
```

The three `zoo.py` runs ran at the same time on 4 cores, one BLAS thread each, on a machine that was swapping. Times
are wall clock. HLc5 (5×5 cells, 500 features) takes about 400 s of each run.

## Reproduction

- The 7 members on V1 and VM equal Fable's `/tmp/fable/m_*_{V1,VM}.npy` after float16 rounding: 100% of scored values
  are equal, the maximum difference after rounding is 0.
- zoo8 V1 / VM against `out/t28/zoo8_*.npy`: the difference stays within one float16 step. Fable averaged
  float16-rounded members; here the float32 members are averaged. The blend gain differs by +5e-5.
- `zoo8_full_test` against `out/t28/zoo8_full_test.npy`: bitwise identical (maximum difference 0.0). Fable's run used
  another process and thread setting.

## Storage for T26: deterministic refit, no coefficient file

The fit has no randomness and solves in float64 with `numpy.linalg.solve`. Two independent processes gave a
bitwise-identical `zoo8_full_test`. A full refit from the official training data takes about 12 minutes on 1 CPU
thread, with a peak RSS of 2.2 GB.

Storing the coefficients would not give a compact file. For each hour-local member, scored hour and group, the file
needs mu and sd (k), coef (k × 4·n_pixels) and rm. Summed over members, that is 8 × 9,800 × (3·180 + 500 + 252 + 36)
plus 9,800 × 186, about 1.06e8 numbers, or 424 MB in float32. So the notebook should call
`zoo.Context(d)`, `zoo.fit_zoo(ctx, "full")` and then `zoo.zoo8(members, FBn3_full)`. FBn3_full still needs its own
persistence, which is part of T26.

## Outputs (train/exp/out/t29/, git-ignored)

- `m_<member>_{V1,VM}.npy`: members as float16, NaN at unscored hours.
- `zoo8_{V1,VM}.npy` and `zoo8_full_test.npy`: float32, NaN at unscored hours.
- `zoo_{V1,VM,full}.json`: comparison with T28, plus seconds per member.
- `t29_eval.json` and `t29_eval_coef.npz`: scores, gains, bootstrap, 5-day blocks and coefficients.
- `t29_build.log`: reproduction of C11b, C13h and C14b, plus the candidate checks.
- Candidates: `out/cands/C15{a,b,c,d}.{csv,zip,txt,json}`.
