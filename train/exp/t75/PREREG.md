# T75 pre-registration: hour-local LightGBM (S37)

Written 2026-12-01 ~20:05 UTC, before any T75 code ran and before any T75 score was seen. Nothing below changes after
`bh-t75-val` runs.

## Member LGBh

One LightGBM booster per scored hour h ∈ {03, 06, 09, 12, 15, 18, 21} UTC and per variable.

- **Fitting rows.** Every training (hour, pixel) row of the context whose hour lies within |hour − h| ≤ 2. The distance
  is non-circular, and rows at 00 UTC are excluded (T43 a1). With |Δh| ≤ 2 neither rule removes anything: 00 UTC is
  3 h from 03 UTC and 21 h from 21 UTC. Every pixel of every such hour is used, with no subsample.
- **Row weight.** exp(−0.5 (Δh / 1.5)²), so 1, 0.801 and 0.411 at |Δh| = 0, 1 and 2.
- **Target.** The stationary residual Y − (G + b), where G is the bilinear GFS at lag 0 (`common.gfs_to_wrf`) and
  b(hour, pixel) is the mean of Y − G over the context's training rows at that hour (the LGBb base of t22b_lgb.py).
  The prediction is G + b + booster.
- **Features.** The LGBr feature set with GFS lags −2..+2 instead of −1..+1, and without the FBn3 ridge columns:
  - bilinear GFS RH, T, U and V at lags −2, −1, 0, +1, +2 (20)
  - the raw 3 × 3 GFS cells around the pixel's nearest GFS cell, 4 variables, the same 5 lags (180)
  - hour (1)
  - static terrain: dem, HDIFF, lat, lon, slope, sin/cos aspect, TPI (8)
  - GFS wind speed and sin/cos direction at lag 0 (3)
  - the hour × pixel bias b (4)

  That is 216 features. Lags come from `common.lag_index`, per period, as in t22b. The ridge columns are dropped
  because the target is no longer a residual over FBn3 and the task lists the features without them.
- **Hyperparameters.** As LGBr (t22b_lgb.py defaults): learning rate 0.06, 127 leaves, min_data_in_leaf 400,
  feature_fraction 0.5, bagging 0.5 every iteration, lambda_l2 5, max_bin 63, at most 2000 rounds, deterministic,
  force_col_wise, seed 0 for every booster.
- **Early stopping.** As LGBr. An inner fit on the window rows up to the last training time minus 12 days. Early
  stopping (100 rounds) on the rows at hour h exactly in the last 12 days, unweighted. Then a refit on all window
  rows with max(best_iter, 20) rounds.
- **Variables.** Only T, U and V are trained. RH's LGBr weight in C19 is 0 (C17b RH weights [0.55, 0.45, 0]), so an
  RH booster could not change any blend of either use. RH is set to LGBr's RH.
- **00 UTC.** No hour-local booster at 00 UTC. The member equals LGBr there, so 00 UTC keeps its current model.
- **Contexts.** V1 (train < June 1, predict June), VM (train < May 1, predict May) and full (all training, predict
  the test). The full boosters are trained only if the gate below passes.

## Uses (the LGBr slot of C19: RH 0, T 0.1275, U 0.15, V 0.09)

- **ADD (i).** The new member takes half of LGBr's slot. The slot becomes 0.5 LGBr + 0.5 LGBh at 03-21 UTC.
- **REP (ii).** LGBh replaces LGBr. The slot becomes LGBh at 03-21 UTC.

Everything else in C19 stays as it is: the other weights, the 00 UTC alphas, the rollout and the U/V gate. The gate
only moves weight between the U-Net slot and the zoo.

## Reference and numbers (L94)

The reference is the **C19 analog** of `train/exp/t74/t74_val.py` (= t62_val "C19") on V1 and VM. It must reproduce
bh-t62-val (V1 0.497853, VM 0.451038) within 1e-6. For each use and fold, the report gives:

- the gain on the official metric over all scored rows of the fold, with per-variable dr
- the paired day-bootstrap p05 (10-day draws, 1e4, seed 0)
- the 5-day block gains and the number of positive blocks
- the L94 check (`t54_lib.l94`: V1 ≥ +0.0015, p05 > 0, ≥ 5 of 6 blocks, VM ≥ −0.0015)

As a diagnostic, it also gives the standalone RMSE of LGBh vs LGBr for T, U and V at 03-21 UTC.

## Build gate (from the task)

A use is built if its **V1 gain ≥ +0.0005 and VM gain ≥ −0.0015**. If neither passes, nothing is built. If one
passes, the full-data boosters are trained and that use gets candidates. If both pass, both are built, and the report
names the one with the larger V1 gain as preferred. The L94 check is reported but does not gate.

## Build (Kaggle CPU)

The build takes `t62_members.npz` from bh-t62-build and `t66_zoo.npz`, `C20d.zip` and `C20dm.zip` from bh-t66-build
v2 (add_tau10). It rebuilds C20d and C20dm, which must match their stored csv by sha256 (the t74_build checks). The
candidates are:

- `C25<u>d`: C20d with M["LGBR"] replaced by the use's slot, rebuilt with `t63_build.rebuild_c19`.
- `C25<u>dm`: the same plus the C19m shift.

Here u = a for ADD and r for REP, and the LGBh full-data test prediction is rounded to float16 as LGBr was. Each
candidate gets sanity checks (columns, ids, rows, finite values, RH in [0, 100]) and the sha256 of its csv and zip.
