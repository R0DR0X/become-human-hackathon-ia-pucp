# T79: the notebook reproduces C20d (S5, S37)

`train/submission_notebook.ipynb` now has TARGET `"C20d"` as the default. C19, C18a, C17b, C15a, C10 and C1 still
work as before. C20d = C19 + the T66 dry-regime zoo member add_tau10 (`train/exp/t66/t66_build.py --config add_tau10`):
at 03..21 UTC the zoo slot is (5 ZOOA1 + DRY_tau10) / 6, RH clipped. DRY_tau10 is zoo5 a1 refitted on all training
days with the extra row weight e(t) = 1 from 2024-05-26 on and exp(−(onset − t) / 10 d) before. The U/V gate moves
weight to this slot; everything else is C19.

Code in the notebook path, all under `train/nb/`. Nothing in `train/exp/t66/` was edited.

- `train/nb/c20d/t66_lib.py` is a byte copy of `train/exp/t66/t66_lib.py` (sha256 e6e32c3d…, the same file the
  bh-t66-build kernel ran). The notebook checks it against `models/manifest.json` "c20d".
- `train/nb/c20d_repro.py` `dry_zoo`: the zoo refit block of `t66_build.py` main() as a function, on the notebook's
  full test rows (row-wise identical to the scored rows t66_build reads). It refits "base" too and asserts that it
  equals ZOOA1, as t66_build does. The assembly is `c19_repro.assemble_c19` with ZOOA1 replaced, as t66_build does
  with `t63_build.rebuild_c19`.
- `train/nb/build_c20d.py` wrote the "c20d" manifest entry (72 lines, all additions) from
  `train/exp/t66/out/bh-t66-build-add_tau10/out/{t66_build.json,C20d.zip}`.
- `train/nb/make_notebook.py` (new section 7e, C20d in sections 0, 3, 7d, 8, 10, 11) and `train/nb/kaggle_push.py`
  (`--target C20d`, now the default; ships the two new files) got the C20d changes.

## Kaggle runs (private, CPU, predict mode, 2026-12-02)

| Kernel | Inputs | Time | Result |
|---|---|---|---|
| `bh-t79-c20d-cpu` | bh-weights, kernel outputs bh-t22b-full, bh-t52-da, bh-t66-build (reference C20d.zip) | 32.3 min | vs C20d.zip: max \|Δ\| RH 0.005, T 0.015, U 0.001, V 0.001; mean \|Δ\| RH 2.7e-6, T 2.0e-7, U 4.9e-7, V 4.2e-7 |
| `bh-t79-c19-cpu` | bh-weights, kernel outputs bh-t22b-full, bh-t52-da, bh-t62-build (reference C19.zip) | 30.3 min | submission sha256 da8ec5d4…, byte-identical to bh-t64-c19-cpu (L109); vs C19.zip max \|Δ\| RH 0.005, T 0.015, U 0.001, V 0.001 |

The differences come from the Da CPU inference (one float16 step of a Da seed on a few values), the same bar as L104
and L109. Built-in checks that passed on Kaggle for C20d: the C19 checks (rollout λ 0.03, zoo5 a1 = zoo5 at
09/12/15 UTC, test-day distances, 19 days with d > 1.5, coefficients), base refit = ZOOA1 at 03..21 UTC (max \|Δ\| 0),
and DRY − ZOOA1 means equal to the bh-t66-build values (RH 0.5487, T 0.0221, U 0.0474, V 0.0463).

Rerun:

```
.venv/bin/python train/nb/kaggle_push.py --mode predict --slug bh-t79-c20d-cpu --cpu --target C20d \
    --kernel-source rodrigopiantoanton/bh-t22b-full --kernel-source rodrigopiantoanton/bh-t52-da \
    --kernel-source rodrigopiantoanton/bh-t66-build
.venv/bin/python train/nb/kaggle_push.py --mode predict --slug bh-t79-c19-cpu --cpu --target C19 \
    --kernel-source rodrigopiantoanton/bh-t22b-full --kernel-source rodrigopiantoanton/bh-t52-da \
    --kernel-source rodrigopiantoanton/bh-t62-build
.venv/bin/python train/exp/t79/fetch.py <slug>          # json/log/txt into train/exp/t79/out/<slug>/
```

C18a, C17b, C15a, C10 and C1 were not rerun. Their code paths only changed in the shared flags: C20d was added to the
target lists, and `C19_PIECES` replaced `TARGET == "C19"`. C20d train mode is documented but was not run. It is the
C19 train mode, and the dry member is refitted from data in both modes.
