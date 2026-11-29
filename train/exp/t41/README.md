# T41: C17b (T39 lever 1): zoo5 plus per-variable weights

This task validates and builds T39's best measured lever (`train/exp/t39/REPORT.md` §2, `t39/f1.py`). No new model is
trained here. zoo5 is the equal mean of the hour-local ridges HLc5, HLd_tau30, HLg_lag6, GLtau30 and HLf_lag0, with RH
clipped to [0, 100]. FBn3, HLa and HLb are left out. Each variable gets its own weights on [ens20, zoo5, LGBr]:

| Variable | ens | zoo5 | LGBr |
|---|---|---|---|
| RH | 0.55 | 0.45 | 0 |
| T | 0.40 | 0.45 | 0.15 |
| U | 0.55 | 0.30 | 0.15 |
| V | 0.55 | 0.35 | 0.10 |

After the blend come the T25 00 UTC model with the C13h alphas (RH 0.5615, T 0.974, U 0.9719, V 0.9602) and the RH
clip, as in C15a and C15c. C17a, the control, uses the same weights with zoo8.

```
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python train/exp/t41/zoo5_full.py        # 4.4 min, 2.1 GB
OPENBLAS_NUM_THREADS=2 .venv/bin/python train/exp/t41/t41_eval.py --json train/exp/out/t41/t41_eval.json   # 5 s
.venv/bin/python train/exp/t41/t41_build.py --coef-npz train/exp/out/t41/t41_eval_coef.npz --names C17b      # 30 s
```

## Validation against the C15c analog

Scores are exact Gram scores from the T25 fitter. The C15c analog reproduces `out/t29/t29_eval.json` exactly (difference
0.0). The bootstrap draws 10 days without replacement, 10,000 times, with seed 0.

| | V1 | gain | p05 | P>0 | VM | gain | p05 | P>0 | pass |
|---|---|---|---|---|---|---|---|---|---|
| C15c analog | 0.49301 | | | | 0.44332 | | | | |
| **C17b** | **0.49442** | **+0.00141** | +0.00073 | 1.000 | **0.44690** | **+0.00359** | +0.00295 | 1.000 | **yes** |
| C17a (zoo8, control) | 0.49380 | +0.00080 | +0.00033 | 0.998 | 0.44633 | +0.00302 | +0.00245 | 1.000 | no (V1 < +0.001) |
| C15c weights with zoo5 (diagnostic) | 0.49356 | +0.00055 | +0.00020 | 0.996 | 0.44379 | +0.00048 | +0.00026 | 1.000 | |

The table below gives the change in r = RMSE / C for each variable against the C15c analog (lower is better):

| | V1 RH | V1 T | V1 U | V1 V | VM RH | VM T | VM U | VM V |
|---|---|---|---|---|---|---|---|---|
| C17b | −0.00129 | −0.00359 | −0.00005 | −0.00071 | −0.00313 | −0.00945 | −0.00096 | −0.00081 |
| C17a | −0.00106 | −0.00259 | +0.00047 | 0.0 | −0.00160 | −0.00961 | −0.00086 | 0.0 |

C17b gains over C15c in each 5-day block:

- V1: +0.0033, +0.0004, +0.0004, +0.0011, +0.0016, +0.0018
- VM: +0.0018, +0.0025, +0.0047, +0.0029, +0.0042, +0.0048

Every block is positive. Almost all of the gain comes from hours other than 00 UTC: the 00 UTC part is −0.00000 on V1 and
−0.00003 on VM. T39 expected V1 0.49442 and VM 0.44690; this run lands within 4e-6 of both. The Gram score and a
materialised C17b prediction agree within 1e-8.

The weights were chosen by looking at both folds (T39). The gain is therefore optimistic. Past validation-to-public
transfer has been about 0.8–0.9.

## Build

- `zoo5_full.py` calls `zoo.fit_zoo(ctx, "full")`, which is deterministic. The zoo8 it returns is bitwise equal to
  `out/t29/zoo8_full_test.npy`, the zoo8 inside C15c.
- `t41_build.py` first uses its own `assemble()` path with the C15c analog coefficients to reproduce C15c.csv. The
  maximum difference is 0.001 after rounding and 0.00052 before it. Then it builds C17b and checks the columns, the
  646,800 rows, the ids, the absence of NaN and RH in [0, 100]. All checks pass.
- C17b: csv sha256 `d88716f0f752d3be7f8c6e6045c278186887175c7701c102903b33fe9e2061e5`, zip sha256
  `aa105b3959b8ef4fcfa2d74f8fa741bbf23c8aad093248a8547624c2dac5dc20`.
- C17a was not built because it does not pass the bar.

## Outputs (git-ignored)

- `out/t41/`:
  - `zoo5_full_scored.npy`: float32, scored test hours only, 10 MB.
  - `zoo5_full.json`: the refit report.
  - `t41_eval.json` and `t41_eval_coef.npz`: scores and coefficients.
  - Logs and timings for each run.
- `out/cands/`: `C17b.{csv,zip,txt,json}`.
