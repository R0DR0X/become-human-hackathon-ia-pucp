# T76 pre-registration: V1-led constrained re-weighting of all families (S37)

Written 2026-12-01, before any T76 scoring. Nothing below changes after the evaluation kernel runs.

## Why

C20d's member weights come from the C17b / C18a / C18r / C19 chain. Each family was added with a weight that was
pre-registered or fitted one at a time. They were never fitted jointly, and D (T71) has no weight at all. L94 says the
public score tracks the V1 gain (public ≈ 0.85 × V1 gain), and VM gains add about 0. So the weights are fitted on V1
only. VM is used only as a veto. L50/T50 showed that fitted weights can overfit when folds disagree. The fit is
therefore shrunk toward the C20d weights, and its real worth is measured by leave-block-out within V1.

## Members (scored rows, RH clipped), per fold f ∈ {V1, VM}

| # | Member | V1 / VM fold version (same inputs as `t71_eval.py` / `t66_val.py`) | Test version (build) |
|---|---|---|---|
| 0 | ens | equal mean of the t8_eval BASE U-Nets (15 V1, 6 VM) | ENS = 2·SLOT − DA3 of the C19 members (as T71) |
| 1 | Da | Da3 = float32 mean of T47Da s0, s1 and T51Da s2 (bh-t58-da, sha256) | mean of the 3 `bh-t52-da` full-data seeds |
| 2 | D | D3 = float32 mean of T46D s0, s1 (bh-t71-dval) and T71D s2 (bh-t71-d), RH clipped | mean of `bh-t71-d` T71D_full_s{0,1,2} |
| 3 | zoo | the C20d zoo slot: 03–21 UTC = RH-clipped mean of the 5 zoo5 a1 members + DRY_tau10 (`t66_lib.member66` "base" and "tau10", `config_zoo("add_tau10")`); 00 UTC = plain zoo5 mean | ZN of `bh-t66-build` v2 `t66_zoo.npz` |
| 4 | LGBr | LGBr_{v1,vm}_val.npy | LGBR of the C19 members |
| 5 | R | rollout (`t58_lib.ar_member`, filled with the plain zoo5 mean) | AR of the C19 members |
| – | H0 | 00 UTC model (`h00.fit_h00`, λ 0.01), alpha = C17b alphas (ALPHA17), fixed | H0 of the C19 members, alpha from the C19 coef |

On VM the dry weight tau10 = exp(−(2024-05-26 − t)/10 d) still applies, though every VM training row is before the onset.
This is the same member definition as in C20d, used unchanged.

## Blend, 00 UTC model and gate

For each variable v, the weights w_v ∈ R⁶ are non-negative and sum to 1. The same w_v is used at every scored hour,
as in C19. The blend is B = Σ_i w_v,i P_i. At 00 UTC the final value is α_v·H0 + (1 − α_v)·B.

The U/V distance gate (κ 0.12, d0 1.5) is generalised to the net slot N = {ens, Da, D}. On day k, with
δ_k = κ·max(0, d_k − d0) and s_k = min(δ_k, w_N) where w_N = w_ens + w_Da + w_D, the weights become
w_eff,k = w + s_k·(e_zoo − w|_N / w_N). That is, s_k is taken from the nets in proportion and given to the zoo. If
w_N = 0, then s_k = 0. At 00 UTC the shift is scaled by (1 − α_v), as in C19. With the C20d weights (w_D = 0,
w_ens = w_Da) this is exactly the C20d gate.

**Prior w0 = C20d weights** on [ens, Da, D, zoo, LGBr, R]:

| v | ens | Da | D | zoo | LGBr | R |
|---|---|---|---|---|---|---|
| RH | 0.23375 | 0.23375 | 0 | 0.3825 | 0 | 0.15 |
| T | 0.17 | 0.17 | 0 | 0.3825 | 0.1275 | 0.15 |
| U | 0.275 | 0.275 | 0 | 0.30 | 0.15 | 0 |
| V | 0.2475 | 0.2475 | 0 | 0.315 | 0.09 | 0.10 |

## Fit (per variable; least squares with a ridge prior toward w0)

On a set of days S:

J_S(w) = SSE_S(w) / SSE_S(w0) + λ_v·‖w − w0‖²,  with w ≥ 0 and Σw = 1.

SSE_S is the exact squared error of the final gated prediction for variable v over the scored rows of S. It is
computed from per-day 7×7 Gram matrices of [P_0..P_5, target] in float64. On 00 UTC rows the target is
(Y − α·H0)/(1 − α), weighted by (1 − α)².

- **Solver.** For RH and T (no gate), J is a convex quadratic on the simplex. The exact minimum comes from enumerating
  all 63 supports (KKT bordered system per support, feasible ones kept, minimum of J). For U and V the gate makes J
  non-convex. Run SLSQP (ftol 1e-14, maxiter 1000) from three starts: w0, the exact no-gate solution, and uniform 1/6.
  Keep the lowest exact J among these and the three starts themselves.
- **λ grid**, per variable: Λ = {0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, ∞}. λ = ∞ means w = w0.
- **λ choice by leave-one-block-out (LOBO)** within V1. The 6 blocks are `t50_lib.blocks5` of the 30 June days, each
  5 days long. For every λ and block b, fit on the other 5 blocks and score block b. The λ_v with the lowest pooled
  held-out r_v is chosen. Ties within 1e-12 relative go to the larger λ.
- **Final weights W\*:** for each v, fit on all 6 V1 blocks with the chosen λ_v.

## Numbers reported (Kaggle CPU kernel bh-t76-eval)

The reference is the **C20d analog** of each fold: w0 with the zoo add_tau10. It must reproduce the t66 V1 add_tau10
score of 0.4983326 within 1e-6. The C19 analog must reproduce bh-t62-val (V1 0.497853, VM 0.451038) within 1e-6. The
Gram path at w0 must equal the direct `materialize` + gate path within 1e-6.

1. **Nested LOBO V1 gain (the honest estimate; the gate number).** For each outer block b, the inner LOBO over the other
   5 blocks (fit on 4, score 1) chooses λ_v^(b) on the same grid with the same rule. The weights are then fitted on the
   5 blocks with that λ and score block b. The held-out per-day SSE are pooled into one V1 score. The gain is measured
   against the C20d analog.
2. **LOBO V1 gain at the chosen λ** (not nested, so mildly optimistic), and the LOBO curve per λ and variable.
3. **In-sample V1 gain** of W\*.
4. **VM gain** of W\* on the VM analog (veto only, never fitted).
5. W\* per variable next to w0, λ_v, nested λ_v^(b) per block, per-variable dr, paired day-bootstrap p5 (10-day draws,
   1e4, seed 0), 5-day block gains, and the L94 rule for information.

## Build rule (fixed now)

**Build only if the nested LOBO V1 gain ≥ +0.0005 AND the VM gain of W\* ≥ −0.0015.** Otherwise nothing is built, and
the result is reported as no pass.

## Build (Kaggle CPU kernel bh-t76-build; only if the rule passes)

- Inputs, all sha256-checked: `bh-t62-build` t62_members.npz and C19.zip; `bh-t66-build` v2 t66_zoo.npz and C20dm.zip;
  `bh-t52-da` T52Da_full_s{0,1,2}; `bh-t71-d` T71D_full_s{0,1,2}; W\* from `bh-t76-eval` t76_eval.json.
- C20d and C20dm are rebuilt with the T71 code path. Their csv sha256 must equal the csvs inside
  `train/exp/t66/out/bh-t66-build-add_tau10/out/C20d.zip` and `C20dm.zip` (16bc8762…, fa50f3cb…).
- A generic 6-member assembly at w0 must reproduce C20d within max |Δ| ≤ 0.002, which is float32 noise plus the 3-decimal
  rounding.
- **C24** = C20d with W\*: the generic 6-member assembly on [ENS, DA3, D3, ZN, LGBR, AR], the same 00 UTC model and
  alphas, and the generalised gate.
- **C24m** = C24 plus the C19m shift: λ RH −0.2534, V +0.1102, D_v = test-period mean of ZOOA1 − SLOT of the C19 members
  per scored hour × pixel (`t66_build.shifted`), rounded to 3 decimals, RH clipped.
- Sanity checks (columns, ids, rows, finite, RH in [0, 100]), sha256 of every csv and zip, and mean |Δ| vs C20d / C20dm.
