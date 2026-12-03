# T91: the notebook reproduces C28l and C28lm2 (S5, S44)

`train/submission_notebook.ipynb` now has TARGET `"C28l"`, the new default, and TARGET `"C28lm2"`. Every other target
(C26, C26m2, C20dm, C20d, C19, C18a, C17b, C15a, C10, C1) is unchanged.

- **C28l** = C26 with the Da half of the U-Net slot replaced by **DaL**, the float32 mean of the 3 full-data
  two-stage-loss Da seeds (`train/exp/t90/dualnet90.py --single-head --split full --l1-epochs 30`, seeds 0, 1, 2: L1 for
  epochs 1-30, then MSE for 31-40), for all variables: SLOT = 0.5 ens20 + 0.5 DaL. Everything else is C26: the 00 UTC
  RH rebuild, α_RH 0.7049, the rollout, the coefficients, and the U/V gate, which now acts on the new slot. This is
  `train/exp/t90/t90_build.py --items L1:item` (T90 amendment A1).
- **C28lm2** = C28l + exactly the C26m2 shift: λ_RH −0.2534 at 03-21 UTC only, λ_V +0.1102. D is the C26m2 D, i.e.
  computed from the C19 members (slot with the original Da, not DaL), as `t90_build.py` `shifted_m2` does. The result is
  rounded to 3 decimals and RH is clipped.
- The notebook states in Spanish that the Da half comes from nets trained with an L1-then-MSE loss, and that C28lm2's
  two constants were fitted on public probes (without the 00 UTC RH part) while C28l is the clean version. This is in
  the title, points 12-13 of the intro, and sections 5b, 7g, 8 and 10.

## Inference path

`--l1-epochs` only changes the training loss. `dualnet90.py` and `train/exp/t46/dualnet.py` were compared on the source
text. Every top-level function and class of `dualnet.py` appears verbatim in `dualnet90.py`, and so do its module
constants and `main()`'s `make_batch` and `predict`. These include DualNet, CoarseEncoder, Block, derived_fields,
make_grid and head_of_hour. The data preparation of `main()` has no diff hunks either; every hunk is an opt-in block.
So DaL is predicted with the Da inference path of `train/nb/da_repro.py` (`prepare` / `predict_da`), and it reuses the
inputs already prepared for Da. The notebook re-checks this on every run with `c28l_repro.same_inference_code`.

## Code

Everything is under `train/nb/`. Nothing in `train/exp/t90` was edited.

- `train/nb/c28l/dualnet90.py` is a byte copy of `train/exp/t90/dualnet90.py` (sha256 f8d48479…, checked against the
  manifest). It is the train-mode script and the reference of the inference check.
- `train/nb/c28l_repro.py` holds:
  - `same_inference_code`, the source-text check;
  - `find_l1`, which finds the weights and checks each sha256 (models dir, `models/`, `$BH_DA_L1`, any Kaggle input);
  - `train_l1`, the train mode.
- `train/nb/make_notebook.py`:
  - adds the flag `DA_L1`;
  - section 5b predicts the 3 DaL seeds after Da. Each seed is compared with its GPU `_test_scored.npy`, whose sha256
    is checked against the manifest. |DaL − Da| is checked against the original run, and `SLOT_L1` is built;
  - section 7g keeps the C19 slot for D;
  - section 8 swaps in `SLOT_L1`;
  - sections 10 and 11 handle C28lm2 and C28l like C26m2 and C26.
- `train/nb/kaggle_push.py`:
  - adds `--target C28l|C28lm2`, with C28l as the default;
  - the default kernel sources add `rodrigopiantoanton/bh-t90-full`;
  - it ships `c28l_repro.py` and `c28l/dualnet90.py`.
- `train/nb/build_c28l.py` and `train/nb/build_c28lm2.py` write the "c28l" and "c28lm2" entries of
  `models/manifest.json` (215 lines, all additions). They read `train/exp/t90/out/bh-t90-full/out/*.json` and
  `train/exp/t90/out/bh-t90-build/out/{t90_build.json,C28l.zip,C28lm2.zip}`.

The `.pt` sha256 values come from a transient download of the bh-t90-full output (Python tempfile, removed on exit),
as in T59:

| File | Bytes | sha256 |
|---|---|---|
| `T90L1_full_s0.pt` | 35,122,887 | `a2c91b2e6682cb8ee2a8f49739178364526c31e90a9844f7f3f165e706aab455` |
| `T90L1_full_s1.pt` | 35,122,887 | `a66c92db0a975f4eb0e0d6896f492443f6aec19434346f69afc2365b5bb4fb67` |
| `T90L1_full_s2.pt` | 35,122,887 | `37a0b79b824d34efef0b305cf0505dd1189327b34c3b0467ed046ffbb0163265` |

The `*_test_scored.npy` files in the same download had the sha256 values that `t90_build.json` recorded.

## Kaggle runs (private, CPU, predict mode, 2026-12-03)

The inputs were bh-weights plus the kernel outputs bh-t22b-full, bh-t52-da, bh-t90-full and bh-t90-build. bh-t90-build
holds the reference zips.

| Kernel | Time | vs reference: max \|Δ\| RH / T / U / V | mean \|Δ\| RH / T / U / V |
|---|---|---|---|
| `bh-t91-c28l-cpu` v1 | 40.1 min (39.5 notebook) | C28l.zip: 0.005 / 0.015 / 0.001 / 0.001 | 3.1e-6 / 2.6e-6 / 5.2e-7 / 4.3e-7 |
| `bh-t91-c28lm2-cpu` v2 | 36.1 min (35.5 notebook) | C28lm2.zip: 0.005 / 0.015 / 0.001 / 0.001 | 4.4e-6 / 2.6e-6 / 5.2e-7 / 5.9e-7 |
| (same run) | | `submission_C28l.csv` vs C28l.zip: 0.005 / 0.015 / 0.001 / 0.001 | 3.1e-6 / 2.6e-6 / 5.2e-7 / 4.3e-7 |

The reference csv sha256 values were checked against the manifest: C28l 53b205f4… and C28lm2 04e32fd8…. Columns, ids
and the 646,800 rows match. The bar is the float16-step agreement of L131/L145 (RH 0.005-0.006, T 0.015, U 0.001,
V 0.001), and both targets meet it. The C28l csv is byte-identical in the two runs (sha256 2c098ee8…). The C28lm2 csv
sha256 is f4590b1d….

Built-in checks that passed:

- **dualnet90.py.** It is a byte copy, and its inference code equals dualnet.py (12 names).
- **DaL seeds.** The CPU inference of each seed vs its GPU `_test_scored.npy` has max |Δ| RH 0.0625, T 0.25,
  U 0.0078, V 0.0078. That is one float16 step, the same as Da. The mean |Δ| is about 1e-5 (RH) and 1-2e-6
  (T, U, V).
- **|DaL − Da|.** The mean is 1.63224 / 0.15907 / 0.25889 / 0.23333, and the mean difference is −0.11907 /
  −0.01695 / 0.00488 / 0.00112. Both equal t90_build.json to 5 decimals.
- **C26 pieces.** These match the manifest:
  - the rh_phys 00 UTC RH;
  - the rollout λ 0.03 and its mean |AR_phys − AR_C19|;
  - the 00 UTC RH coefficients [0.250802, 0, 0, 0.044259, 0.704939];
  - the gate, with 19 days with d > d0.
- **C28lm2 D.** <D,D>/N and the mean D equal T63 to 6 decimals, and the T83 means (RH00, RH03, V) also match.
  254 RH values were clipped, the same as bh-t90-build.

bh-t91-c28lm2-cpu v1 failed after 35 min in section 7g with `NameError: C20DM`. The new `SH` line was a dict literal
that evaluated every recipe. That bug would also have broken C20dm and C26m2. It was fixed to a conditional
expression, so for C20dm and C26m2 it is the same as before. A local check exec'd the generated line with only the
target's recipe defined, for all three targets. v2 ran the fixed notebook. bh-t91-c28l-cpu ran before the fix, but
the changed line sits in the `if SHIFT:` cell, which C28l does not execute. The final notebook is otherwise
identical to the one C28l ran.

The other targets were not rerun. Their configuration flags evaluate identically to the previous notebook, checked
for all 10 old targets, and `DA_L1` is False for them. Every new code line is guarded by `DA_L1` or is a C28lm2
branch. Two lines were changed in a way that is equivalent for the old targets: the `SH` selection, and
`SH["lam"]` / `SH["D"]` in place of `C26M2[...]` for C26m2.

## Train mode (documented, not run)

C28l / C28lm2 train mode is the C26 train mode plus 3 DaL nets. Each net is
`train/nb/c28l/dualnet90.py --split full --single-head --l1-epochs 30 --seed {0,1,2}`, run with the other Da args from
the manifest (W64, lags −2..2, 40 epochs, lr 1e-3, wd 1e-2, dropout 0.1, noise 0.05, batch 32, EMA 0.999). Each takes
about 16 min on a T4.

## Rerun

```
.venv/bin/python train/nb/kaggle_push.py --mode predict --slug bh-t91-c28l-cpu --cpu --target C28l \
    --kernel-source rodrigopiantoanton/bh-t22b-full --kernel-source rodrigopiantoanton/bh-t52-da \
    --kernel-source rodrigopiantoanton/bh-t90-full --kernel-source rodrigopiantoanton/bh-t90-build
.venv/bin/python train/exp/t91/fetch.py bh-t91-c28l-cpu        # json/log/txt into train/exp/t91/out/<slug>/
```

For C28lm2, use `--slug bh-t91-c28lm2-cpu --target C28lm2`.
