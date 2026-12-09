# T81: the notebook reproduces C20dm (S5, S39)

`train/submission_notebook.ipynb` now has TARGET `"C20dm"`. `"C20d"` is still the default, and every other target is
unchanged. C20dm = C20d + λ_v·D_v, with λ RH −0.2534, T 0, U 0, V +0.1102. D_v is the test-period mean of
(ZOOA1 − U-Net slot) per scored hour × pixel, taken from the C19 members. The result is rounded to 3 decimals and RH is
clipped to [0, 100], as in the emit/`shifted` code of `train/exp/t63/t63_build.py` and `train/exp/t66/t66_build.py`.
The two λ were fitted on public-leaderboard probes (T63, L110). The notebook says so in Spanish, in point 9 of the
intro and in sections 3, 7f and 10, and it names C20d as the clean version.

Code (all under `train/nb/`; nothing in `train/exp/t63` or `t66` was edited):

- `train/nb/c20dm_repro.py`: holds `period_mean_d`, `d_rows`, `d_stats` and `shifted`. These are the D block and
  `shifted` of t66_build.py main() turned into functions, with the same float64 G, the same per-hour mean and the
  same id → (hour // 3, row, col) mapping. The rounding and clip run in the same order.
- `train/nb/make_notebook.py`:
  - Adds C20dm to the intro, the config cell (new flag `DRY_ZOO`), and sections 3, 5b, 7, 7c, 7d, 7e and 8.
  - New section 7f computes D before section 8 frees ZOOA1 and SLOT. It then checks <D,D>/N and the mean of D
    against the T63 log values stored in the manifest.
  - Section 10 writes C20d (`submission_C20d.csv`), reads it back and applies the shift to get `submission.csv`.
  - Section 11 compares both files with C20dm.zip and C20d.zip.
- `train/nb/kaggle_push.py`: `--target C20dm` (same default kernel sources as C20d); also ships `c20dm_repro.py`.
- `train/nb/build_c20dm.py` writes the "c20dm" entry of `models/manifest.json` (80 lines, all additions). It takes
  the entry from `train/exp/t66/out/bh-t66-build-add_tau10/out/{t66_build.json,C20dm.zip}` and from the "D stats"
  line of `train/exp/t63/out/bh-t63-combo/bh-t63-combo.log`.

## Kaggle run (private, CPU, predict mode, 2026-12-02)

| Kernel | Inputs | Time | Result |
|---|---|---|---|
| `bh-t81-c20dm-cpu` | bh-weights, kernel outputs bh-t22b-full, bh-t52-da, bh-t66-build | 36.7 min (05:33 → 06:10 UTC) | vs C20dm.zip: max \|Δ\| RH 0.006, T 0.015, U 0.001, V 0.001; mean \|Δ\| RH 4.1e-6, T 2.0e-7, U 4.9e-7, V 5.7e-7 |

Built-in checks on this run:

- D: <D,D>/N and the mean of D equal the T63 values to 6 decimals, for example RH 12.139066 vs 12.139063 and mean
  −1.353056.
- RH clip: 240 values, the same as bh-t66-build.
- C20d written on the way: `submission_C20d.csv`, sha256 35875309…, byte-identical to bh-t79-c20d-cpu. Against
  C20d.zip it differs by RH 0.005, T 0.015, U 0.001, V 0.001.
- All C19/C20d checks passed: λ, zoo5 a1 = zoo5 at 09/12/15 UTC, gate distances, base = ZOOA1, and the DRY means.

The differences are within the float16-step bar of L104 (RH 0.006, T 0.017) and L131. Their source is the Da CPU
inference, as for C20d. A tiny D difference can flip a 3-decimal rounding, which adds at most 0.001 on RH and V.

Rerun:

```
.venv/bin/python train/nb/kaggle_push.py --mode predict --slug bh-t81-c20dm-cpu --cpu --target C20dm \
    --kernel-source rodrigopiantoanton/bh-t22b-full --kernel-source rodrigopiantoanton/bh-t52-da \
    --kernel-source rodrigopiantoanton/bh-t66-build
.venv/bin/python train/exp/t81/fetch.py bh-t81-c20dm-cpu      # json/log/txt into train/exp/t81/out/<slug>/
```

The other targets were not rerun. Their code paths changed only in the shared flags: C20dm was added to the target
lists, and `DRY_ZOO` replaced `TARGET == "C20d"`, which is true for C20d exactly as before. C20dm train mode is the
C20d train mode followed by the same shift, and it was not run.
