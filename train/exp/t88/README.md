# T88: the notebook reproduces C26 and C26m2 (S5, S43)

`train/submission_notebook.ipynb` now has TARGET `"C26"`, which is the new default, and TARGET `"C26m2"`. Every other
target (C20dm, C20d, C19, C18a, C17b, C15a, C10, C1) is unchanged.

- **C26** = C20d plus the T83 00 UTC RH rebuild (`train/exp/t83/t83_build.py`, L139):
  - (a) The RH of the 00 UTC model comes from `h00.fit_h00(lam=0.01, rh_phys=True)`, fitted on all training 00 UTC
    frames. T, U and V come from the usual model, and the notebook checks they are equal.
  - (b) At 00 UTC, for RH only, the zoo weight is 0 and goes to the U-Net slot.
  - (c) α_RH is 0.7049391116252829.
  - (d) The rollout is re-run from the rh_phys 00 UTC frame. Its inner λ choice also uses rh_phys
    (`t83_lib.ar_member83`).

  Then the U/V gate is applied, as in C19 and C20d.
- **C26m2** = C26 + λ·D. λ_RH is −0.2534 at 03-21 UTC only (0 at 00 UTC). λ_V is +0.1102 at all scored hours. D is
  the C20dm D, taken from the C19 members. The result is rounded to 3 decimals and RH is clipped.
- The notebook states in Spanish that C26m2's two constants were fitted on public-leaderboard probes (T63, L110),
  without the 00 UTC RH part, and that C26 is the clean version. This is in points 10-11 of the intro and in
  sections 3, 7g and 10.

Code (all under `train/nb/`; nothing in `train/exp/t83` was edited):

- `train/nb/c26/t83_lib.py` is a byte copy of `train/exp/t83/t83_lib.py` (sha256 b46f55e8…, checked against the
  manifest).
- `train/nb/c26_repro.py` holds the C26 and C26m2 blocks of `t83_build.py` main() and its `rebuild`, turned into
  functions:
  - `h00_phys`, `rollout_phys`, `h00_rh`
  - `coef_c26` (the same float64 arithmetic)
  - `assemble_c26` (c19_repro.assemble_c19 with the C26 coefficients)
  - `row_hours`, `lam_rows_c26m2`, `d_stats83`
  - `shifted`: the per-row-λ `shifted` of t83_build.py
- `train/nb/make_notebook.py`:
  - Adds the flags `RH00`, `SHIFT` and `BASE`.
  - New section 7f runs the rh_phys 00 UTC model and the rollout. The old 7f becomes 7g and covers C20dm and
    C26m2.
  - Section 8 assembles C26.
  - Section 10 writes `submission_C26.csv` and then the C26m2 shift.
  - Section 11 also compares the C26 written on the way.
- `train/nb/kaggle_push.py`:
  - Adds `--target C26|C26m2`, with C26 as the default.
  - Uses the same default kernel sources as C20d.
  - Ships `c26_repro.py` and `c26/t83_lib.py`.
- `train/nb/build_c26.py` and `train/nb/build_c26m2.py` write the "c26" and "c26m2" entries of `models/manifest.json`
  (176 lines, all additions). They read `train/exp/t83/out/bh-t83-build/out/{t83_build.json,C26.zip,C26m2.zip}`.

## Kaggle runs (private, CPU, predict mode, 2026-12-03)

Inputs for both runs: bh-weights, plus the kernel outputs bh-t22b-full, bh-t52-da and bh-t83-build.

| Kernel | Time | vs reference: max \|Δ\| RH / T / U / V | mean \|Δ\| RH / T / U / V |
|---|---|---|---|
| `bh-t88-c26-cpu` | 33.3 min (32.8 notebook) | C26.zip: 0.005 / 0.014 / 0.001 / 0.001 | 2.7e-6 / 1.9e-7 / 4.9e-7 / 4.1e-7 |
| `bh-t88-c26m2-cpu` | 42.0 min (41.4 notebook) | C26m2.zip: 0.006 / 0.014 / 0.001 / 0.001 | 4.0e-6 / 1.9e-7 / 4.9e-7 / 5.6e-7 |
| (same run) | | `submission_C26.csv` vs C26.zip: 0.005 / 0.014 / 0.001 / 0.001 | 2.7e-6 / 1.9e-7 / 4.9e-7 / 4.1e-7 |

The bar is the float16-step agreement of L131/L133: RH 0.005-0.006, T 0.015, U 0.001, V 0.001. Both targets meet it.
The source of the differences is the Da CPU inference, as for C20d and C20dm. The C26 csv is byte-identical in the two
runs (sha256 4879af06…).

Built-in checks that passed on both runs:

- rh_phys 00 UTC model: T/U/V equal the usual model (max |Δ| 0). The RH mean difference is 0.90078, and the mean
  |Δ| is 1.50386, equal to bh-t83-build.
- Rollout: the inner λ is 0.03. Mean |AR_phys − AR_C19| is 0.79648 / 0.03752 / 0.04091 / 0.04147, equal to
  bh-t83-build.
- The C26 coefficients at 00 UTC for RH are [0.250802, 0, 0, 0.044259, 0.704939], equal to the manifest. All C19
  coefficients are unchanged.
- C26m2 D: <D,D>/N and the mean of D equal T63 to 6 decimals. The T83 means (RH00 −0.770979, RH03 −1.436210,
  V −0.004673) also match. 256 RH values were clipped, the same as bh-t83-build.

Rerun:

```
.venv/bin/python train/nb/kaggle_push.py --mode predict --slug bh-t88-c26-cpu --cpu --target C26 \
    --kernel-source rodrigopiantoanton/bh-t22b-full --kernel-source rodrigopiantoanton/bh-t52-da \
    --kernel-source rodrigopiantoanton/bh-t83-build
.venv/bin/python train/exp/t88/fetch.py bh-t88-c26-cpu        # json/log/txt into train/exp/t88/out/<slug>/
```

For C26m2, use `--slug bh-t88-c26m2-cpu --target C26m2`.

The other targets were not rerun. They share only the flag lists and a few generalized lines:

- `BASE` is used for the test-means label.
- The section 7g/10/11 shift code takes the C20dm branch with the same calls as before.
- `ctx` is now freed in 7e only when `RH00` is false.

C26 and C26m2 train mode is the C20d train mode followed by these steps; it was not run.
