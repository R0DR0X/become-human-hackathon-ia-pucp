# T85 pre-registration: rollout fixes (S41, S42; Opus audit, L138)

Written on 2026-12-02, before any T85 scoring. Nothing below is changed after the validation kernel runs.

## Why

The rollout member R (T54 (a) / T58, the linear PC-space autoregression from the 00 UTC frame) picks its ridge λ by
rolling out the last 14 training days of the fold. The folds picked λ 0.1 (V1) and 0.3 (VM); the full-data build that
ships in C19/C20d picked 0.03 (bh-t62-build), and V2 (train ≤ Jun 15) also picks 0.03 (bh-t66-val). So the shipped
member was never measured at the λ it ships with, and its inner curve is flat (0.01-0.1 within 1 %). R is also
trained one step ahead with teacher forcing and then run 23 steps (exposure bias; DAgger, Venkatraman et al. 2015).

## Reference: the C20d analog per fold

`train/exp/t78/t78_val.py` "C20d" (V1, VM) and `train/exp/t66/t66_val.py` add_tau10 (V2), unchanged: members
[ens, Da, zoo, LGBr, R] with `weights19` (rollout RH 0.15, T 0.15, U 0, V 0.10, taken proportionally from the other
slots), C17b alphas at 00 UTC, zoo = `t66_lib.config_zoo("add_tau10")`, U/V distance gate κ 0.12, d0 1.5.

- V1: train ≤ May 31, validate June. Must reproduce bh-t78-val 0.4983326.
- VM: train ≤ Apr 30, validate May. Must reproduce bh-t78-val 0.4514645.
- V2: train ≤ Jun 15, validate Jun 16-30; ens20, Da and LGBr are the V1-fold predictions restricted to Jun 16-30
  (no V2 nets exist), the zoo, 00 UTC model, rollout and gate distance are refitted on ≤ Jun 15 (as T66). Must
  reproduce bh-t66-val add_tau10 0.4981375.

R in the reference = `t58_lib.ar_member` (λ chosen on the last 14 training days of the fold).

## Options (only R changes; slot weights, zoo, gate and everything else as the reference)

Basis, GFS features, design, standardisation, unpenalised intercept and penalty λ·n·I as T54 (a).

| Option | R |
|---|---|
| L003 | fixed λ = 0.03 |
| L01 | fixed λ = 0.1 |
| L03 | fixed λ = 0.3 |
| Lbag | equal mean of the L003, L01 and L03 rollouts (state mean, then back-projection; RH clipped) |
| Lvar | λ per output variable: separate ridge solve per output block (the 75 PCs of each variable's increment), λ_v chosen on the last 14 training days of the fold: the T58 inner rollouts with one λ from `LAM_GRID` for all blocks, the z-space SSE at 03-21 UTC split by block, λ_v = argmin per block (first in grid order on ties); then refit on all training transitions with λ_v |
| DAg | DAgger, 3 rounds: round 0 = the teacher-forced T58 fit; round k rolls out every training day of the fold from the 00 UTC model's state with the round k−1 model and adds every rolled-out transition (rolled state ẑ_{h−1} and the GFS features of hour h → target z_h − ẑ_{h−1}, true z_h) to the data set (teacher-forced transitions + all rounds aggregated), then refits. Training-day start states come from 00 UTC models cross-fitted over 5 contiguous blocks of the training 00 UTC frames (so the start error is out of sample). λ is chosen as T58 does: the whole 3-round procedure on the days before the last 14, rollout of the last 14 from the 00 UTC model fitted on the earlier days, z-space SSE at 03-21 UTC, argmin over `LAM_GRID`. Rounds 1 and 2 are reported as diagnostics only |

Each option also has an RH/T-only version (`_rht`): the new R in the RH and T channels, the reference R in U and V
(so U and V equal the reference exactly; U is already identical in every version because its rollout weight is 0).

## Reported (per fold V1, V2, VM and per option, both versions)

Score, total gain vs the C20d analog, per-variable gain −Δr_v/4 (sums to the gain), RH/T gain g_RHT = −(Δr_RH + Δr_T)/4,
paired day-bootstrap p5 of the total gain (10 days, 10,000 draws, seed 0) and of the RH/T-only version, 5-day block
gains, the λ used, inner SSE curves, R alone.

## Pass rule (fixed now)

Full version of option X passes if all hold:

1. g_RHT ≥ +0.0001 on V1 and on V2;
2. VM total gain ≥ −0.0015 (veto);
3. wind does not worsen: −Δr_V/4 ≥ −0.00002 on V1 and on VM (U identical by construction, asserted).

If the full version fails only condition 3, the RH/T-only version X_rht is judged instead by conditions 1 and 2 (its
condition 3 holds by construction).

Choice among the passing (version-resolved) options: the highest (g_RHT,V1 + g_RHT,V2) / 2; ties within 1e-6 go to the
earlier entry of L01, L03, Lbag, Lvar, DAg. L003 is reported but never built: on the full data the inner choice is
already 0.03 (bh-t62-build), so L003 is C20d itself on the test period. If nothing passes, nothing is built.

## Build (only if an option passes; private Kaggle CPU kernel bh-t85-build)

Inputs (sha256-checked): bh-t62-build `t62_members.npz` and bh-t66-build (add_tau10, v2) `C20d.zip`, `C20dm.zip`,
`t66_zoo.npz`.

1. C20d rebuilt from the members with the zoo slot ZN of `t66_zoo.npz` (t78_build `rebuild` arithmetic) and C20dm =
   C20d + the C19m shift (λ RH −0.2534, V +0.1102, D from the C19 members); both csv sha256 must equal the bh-t66-build
   csvs.
2. R recomputed on the test period with the full-data T58 procedure and the stored test 00 UTC model frames (`H0`);
   must reproduce the stored `AR` (max |Δ| < 1e-3).
3. R of the chosen option on the full data (fixed λ / bag / per-variable λ chosen on the last 14 training days /
   DAgger with λ chosen on the last 14 training days), RH/T-only if that version was chosen.
4. C27r = C20d with that R; C27rm = C27r + the C19m shift (RH clipped). Sanity checks (columns, ids, rows, finite,
   RH in [0, 100]), U identical to C20d / C20dm (and V too for an RH/T-only version), sha256 of csv and zip.

Nothing is submitted by T85; the parent submits.

## Kernels

- `bh-t85-val-smoke` (3 GFS groups, code path only), `bh-t85-val`: CPU, private, no internet.
- `bh-t85-build`: CPU, private, no internet, only if `bh-t85-val` passes an option.
