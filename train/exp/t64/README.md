# T64: the notebook reproduces C19 (S5, S33)

`train/submission_notebook.ipynb` now has TARGET `"C19"` as the default. C18a, C17b, C15a, C10 and C1 still work as
before. C19 = C18a + the three T62 pieces (`train/exp/t62/t62_build.py`):

- the T58 rollout member AR, with its own weight per variable (RH 0.15, T 0.15, U 0, V 0.10);
- zoo5 with HLc5, HLd_tau30, HLg_lag6 and HLf_lag0 refitted at 03..21 UTC in the non-circular a1 mode;
- the U/V distance gate (κ 0.12, d0 1.5).

Code in the notebook path, all under `train/nb/`. The T43/T54/T58/T62 files were not edited.

- `train/nb/c19/{t54_lib,t58_lib,zoo43}.py` are byte copies of `train/exp/t58/t54_lib.py`, `train/exp/t58/t58_lib.py`
  and `train/exp/t43/zoo43.py`. The notebook checks their sha256 against `models/manifest.json` "c19".
- `train/nb/c19_repro.py` holds the C19 blocks of `t62_build.py` main() (rollout on the test period, zoo5 a1,
  per-day distance, rollout coefficients + gate), turned into functions.
- `train/nb/build_c19.py` wrote the "c19" manifest entry (410 lines, all additions) from
  `train/exp/t62/out/bh-t62-build/out/{C19.json,t62_build.json}`.
- `train/nb/make_notebook.py`, `train/nb/kaggle_push.py` (`--target C19`, now the default) and
  `train/nb/bh_repro.py` (`find_reference(..., extra=())`) got the C19 changes.

## Kaggle runs (private, CPU, predict mode, 2026-12-01)

| Kernel | Inputs | Time | Result |
|---|---|---|---|
| `bh-t64-c19-cpu` | bh-weights, kernel outputs bh-t22b-full, bh-t52-da, bh-t62-build (reference C19.zip) | 34.0 min | vs C19.zip: max \|Δ\| RH 0.005, T 0.015, U 0.001, V 0.001; mean \|Δ\| RH 2.7e-6, T 2.0e-7, U 5.2e-7, V 4.1e-7 |
| `bh-t64-c15a-cpu` | bh-weights, dataset bh-t59-ref | 24.2 min | submission sha256 fea99d16…, byte-identical to L67/L104 (max \|Δ\| vs C15a.csv RH 0.010, T 0.016, U 0.003, V 0.002) |

The C19 differences come from the Da CPU inference. Each seed is stored in float16, and the CPU prediction differs
from the GPU run by at most one float16 step on a few values. T62 built C19.zip from the saved GPU predictions. These
differences are within the C18a bar of L104 (RH 0.006, T 0.017, U 0.001, V 0.001).

Built-in checks that passed on Kaggle:
- rollout λ = 0.03, the same as the manifest;
- zoo5 a1 equals zoo5 at 09/12/15 UTC (max \|Δ\| 0);
- the test-day distances d match the manifest (max \|Δ\| 5e-5, from rounding to 4 decimals); 19 of 33 days have
  d > 1.5;
- the C19 coefficients match the manifest.

Rerun:

```
.venv/bin/python train/nb/kaggle_push.py --mode predict --slug bh-t64-c19-cpu --cpu --target C19 \
    --kernel-source rodrigopiantoanton/bh-t22b-full --kernel-source rodrigopiantoanton/bh-t52-da \
    --kernel-source rodrigopiantoanton/bh-t62-build
.venv/bin/python train/nb/kaggle_push.py --mode predict --slug bh-t64-c15a-cpu --cpu --target C15a \
    --extra-dataset rodrigopiantoanton/bh-t59-ref
.venv/bin/python train/exp/t64/fetch.py <slug>          # json/log/txt into train/exp/t64/out/<slug>/
```

C19 train mode is documented in the notebook but was not run. It is the C18a train mode; the C19 pieces are refitted
from data in both modes.
