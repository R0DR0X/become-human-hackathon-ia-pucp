# T77: dry-regime Da on the V2 fold (S37)

**Result: no pass, no candidate.** Both Da-dry variants lose to plain Da on V2 and on V1. Following the pre-registered
rule (`PREREG.md`, written before any run), the full-data Da-dry runs are not used and nothing is built. Everything ran
on private Kaggle kernels (S25). Nothing was submitted or made public.

## What was tested

`dualnet77.py` is a copy of `t46/dualnet.py`, which is not edited. It adds two opt-in options, `--split V2` and
`--dry-weight {w3, tau10}`. The weights are per-sample loss weights, normalised to mean 1:

- w3: ×3 for t ≥ 2024-05-26.
- tau10: exp(−(onset − t)/10 d) before the onset, 1 after.

`check77.py` (kernel bh-t77-smoke) passed 41/41:

- Without the options, the output is byte-identical to dualnet.py.
- `--dry-weight` with all weights equal to 1 also gives byte-identical output.
- The weight formulas match the PREREG.
- The V2 fold ends at 2024061523.
- The full-data path works.

All runs use the Da settings (`--single-head`, T47/T52), seeds 0-2. The seeds are shared across configs, so the runs are
paired. Plain Da was retrained in the same kernel as the matched reference.

## Analogs (`out/bh-t77-eval/out/t77_eval.json`)

The analogs are built as in T66:

- The zoo side is refitted per fold: zoo5 a1, DRY_tau10, the 00 UTC model, the rollout and the gate.
- **On V2, ens20 and LGBr are the V1-fold predictions** (trained ≤ May 31) restricted to Jun 16-30, as T66 did. Only
  the Da half of the slot is trained on V2.

**Reference check:** with the T47/T51 Da3 in the slot, the C19 and C20d analogs reproduce bh-t66-val exactly (Δ 0.0 on
both folds).

**Gains vs plain Da** (3-seed means) in the C20d analog. The primary analog decides; the C19 analog agrees within
1e-4.

| Config | V2 gain | V2 p5 | V2 blocks + | V1 gain | V1 p5 | V1 blocks + | per-seed V2 (paired) | per-seed V1 (paired) |
|---|---|---|---|---|---|---|---|---|
| w3 | **−0.00077** | −0.00106 | 0/3 | −0.00025 | −0.00086 | 2/6 | −0.00162, +0.00020, −0.00070 | +0.00048, −0.00088, −0.00014 |
| tau10 | **−0.00212** | −0.00278 | 0/3 | −0.00296 | −0.00413 | 0/6 | −0.00199, −0.00233, −0.00185 | −0.00260, −0.00292, −0.00307 |

- The plain Da analog (C20d) scores **V2 0.505825** (per seed 0.505276, 0.505045, 0.505346) and **V1 0.498502**
  (per seed 0.497639, 0.498210, 0.498083).
- dr is positive (worse) on every variable for tau10 on both folds. For w3 it is positive on every variable on V2, and
  on V1 for every variable except V.

**Standalone scored-hour scores** (3-seed mean, with the single seeds in brackets):

| Fold | Plain Da | w3 | tau10 |
|---|---|---|---|
| V2 | 0.49478 [0.48363, 0.48213, 0.48157] | 0.49190 [0.47785, 0.48372, 0.48047] | 0.47924 [0.46885, 0.46699, 0.46883] |
| V1 | 0.47772 [0.46457, 0.46876, 0.46942] | 0.47774 [0.46930, 0.46690, 0.47032] | 0.45759 [0.44962, 0.45013, 0.44817] |

**Side finding (diagnostic, not part of the rule).** Plain Da trained on data up to Jun 15 scores 0.49478 alone on
Jun 16-30. The V1-fold Da3 (trained up to May 31) scores 0.46501 alone on the same days. In the C20d analog that is
0.50583 vs 0.49814. Two more weeks of recent data help Da far more than reweighting the days it already has. tau10 cuts
the effective sample to about 40 % of the rows (eff_rows 1178 of 2935 on full data), and it loses the most.

## Decision (PREREG)

The pass condition is V2 ≥ +0.0005 and V1 ≥ −0.0005 vs plain Da. No config passes (`decision.pick = null`). The 6
full-data Da-dry runs in `bh-t77-full` are therefore unused, and no C20dy or C20dym is built. The build path was still
proven by `t77_build.py --self-test` (bh-t77-smoke):

- C19, C20d and C20dm are rebuilt csv-identical to C19.zip and to the T66 add_tau10 C20d and C20dm.
- With DAy = DA3, C20dy equals C20d and C20dym equals C20dm, with max |Δ| 0.0.

## Compute

| Kernel | Type | What | Wall |
|---|---|---|---|
| bh-t77-smoke | CPU | check77 41/41, build self-test | 30.5 min |
| bh-t77 | GPU T4×2 | 18 runs: {Da, w3, tau10} × seeds 0-2 × {V2, V1} | 65.8 min |
| bh-t77-full | GPU T4×2 | 6 runs: {w3, tau10} × seeds 0-2, full data (unused) | 32.0 min |
| bh-t77-eval | CPU | V2/V1 analogs, decision | 5.1 min |

The GPU total is 1.63 session-h, about 3.3 T4-h. Neither GPU kernel queued for more than about 15 min.

## Files

`dualnet77.py`, `t77_runs.py`, `check77.py`, `t77_eval.py`, `t77_build.py`, `kaggle_t77.sh`
(`smoke | gpu | full | eval | build | status | fetch`), `PREREG.md`.
