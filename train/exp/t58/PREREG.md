# T58 pre-registration: the rollout member in its own blend slot (S29, S30)

Written on 2026-11-30, before any T58 scoring. Nothing below is chosen from a T58 number. The T54 settings of the
rollout are reused as they are; T54's result is used only for the decision to run T58 (L98, S30), not to set a weight.

## Reference: the C18a analog

C17b with its U-Net slot = 0.5 ens + 0.5 Da, everything else unchanged (T51/T52 protocol):

- ens: the mean of `t8_eval.BASE[fold]` U-Net validation files (15 on V1, 6 on VM), RH clipped.
- Da: the float32 mean of the 3 Da seeds used for T51/T52 (`T47Da_<fold>_s0`, `T47Da_<fold>_s1`, `T51Da_<fold>_s2`,
  `dualnet.py --single-head`), RH clipped. Uploaded byte for byte as the private dataset `bh-t58-da` and sha256-checked
  in the kernel against `train/exp/t58/da_sha256.json`.
- zoo5: refitted in the kernel from the official data (`t50_lib.member50`, as bh-t50-val / bh-t54-val), mean of the
  5 members, RH clipped.
- LGBr: `LGBr_<fold>_val.npy` (bh-t22b-v1 / bh-t22b-vm), RH clipped.
- Per-variable weights on [ens, Da, zoo5, LGBr]: RH .275/.275/.45/0, T .20/.20/.45/.15, U .275/.275/.30/.15,
  V .275/.275/.35/.10. At 00 UTC: alpha_v · h00 + (1 − alpha_v) · blend, alpha = the C17b (C13h) alphas.

## Rollout member R

Exactly T54 (a) (`train/exp/t58/t54_lib.py` is a byte copy of `train/exp/t54/t54_lib.py`): per-variable PCA, top 75
components / C_v; GFS projected on the top 25 per variable at h−1, h, h+1; hour one-hot; ridge on the increment,
teacher-forced on same-day transitions; lambda chosen by rolling out the last 14 training days; rollout from the
projection of the fold's 00 UTC model at 00 UTC. Days without a 00 UTC frame take zoo5 on their rows. RH clipped.

## Candidate C18r analog

R gets its own slot. For each variable group g, with weight w_g:

- RH_T = (RH, T), U_V = (U, V);
- W_v = [(1 − w_g) · C18a weights of v, w_g] on [ens, Da, zoo5, LGBr, R], so the other slots give up weight in
  proportion;
- 00 UTC: alpha_v · h00 + (1 − alpha_v) · W_v · members, with the same alphas.

**Grid:** w_g ∈ {0.10, 0.15, 0.20}, chosen independently per group (9 combinations).

## Weight choice: leave one block out

- Blocks: the 5-day blocks of V1 and VM (`t50_lib.blocks5`), 6 + 6 = 12.
- For each held-out block, each group's w_g is the grid point that minimises, over the other 11 blocks pooled, the mean
  over the group's variables of sqrt(Σ SSE_v / Σ n) / C_v. Ties go to the smaller weight.
- The held-out block is scored with that weight. The evaluated block never takes part in choosing its own weight.
- The weights for the test candidate are the same argmin over all 12 blocks.

## Decision rule (L94), on the LOBO prediction against the C18a analog

Pass only if all four hold:
1. V1 gain ≥ +0.0015;
2. V1 paired day-bootstrap p5 > 0 (10 of the days, 10,000 draws, seed 0);
3. at least 5 of the 6 V1 five-day blocks positive;
4. VM gain ≥ −0.0015 (VM is only a veto).

Diagnostics only, not used for the decision: the 9 fixed-weight combinations on both folds, R alone, error correlations.

## Checks in the kernel

- The C17b analog reproduces t41 (V1 0.49442, VM 0.44690) within 5e-5.
- The C18a analog reproduces T51's C17b_Da (V1 0.49612, VM 0.44803) within 2e-4; zoo5 is refitted in float32 here, the
  T51 pack used float16 zoo files.
- The Gram-matrix SSE equals the materialised C18a analog to a relative 1e-3.
- R alone reproduces T54 (V1 0.40670, VM 0.35331) within 1e-4.
- A self-test with every w_g = 0 gives a gain of exactly 0.

## Build (only if the rule passes)

Private Kaggle CPU kernel `bh-t58-build`, with the `train/exp/t52/t52_build.py` logic:
1. Run the notebook pipeline (TARGET C17b, predict mode) up to the assembly cell; build C18a with the slot
   0.5 ENS + 0.5 Da (bh-t52-da) and check it against `C18a.zip` (sha256 7af9ef78…, kernel output bh-t52-build).
2. Roll R out on the test period: the basis and AR are fitted on all training days, lambda from the last 14 training
   days, initial state = the projected 00 UTC model (the notebook's `h00_model`) at each test 00 UTC frame.
3. C18r = C18a with the R slot at the all-12-block weights; zipped, with sha256 and a one-line description.

Nothing is submitted by T58; the parent submits.

## Kernels

- `bh-t58-val-smoke` (3 GFS groups, code path only) and `bh-t58-val`: CPU, private, no internet.
- `bh-t58-build`: CPU, private, no internet, only if `bh-t58-val` passes.
