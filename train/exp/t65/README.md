# T65: rollout v2 inside C19 (S32)

**Result:** C20r and C20r+m are built and pass every sanity check. The V1 analog of C20r is **negative**:
−0.00203 vs the C19 analog, p5 −0.00393, with 1 of 6 blocks positive. Under L94 that predicts a public score about
0.0017 below C19. This number is information only and does not gate the build (S32).

All computation ran in private Kaggle CPU kernels. This PC only edited code, pushed the kernels and downloaded the
JSON, logs and zips (S25). Nothing was submitted.

## What rollout v2 is

`PREREG.md` was written before any scoring. The T58 rollout (pooled ridge, 75 PCs, λ picked on the last 14 training
days) is replaced by:
- **Fits:** an hour-local + tau30 weighted ridge for each target hour h = 1..23. The weight is
  exp(−0.5 (Δh/2)²) · exp(−age/30), the zoo HLd_tau30 weighting, non-circular. The penalty is λ·Σw·I.
- **State:** 75 or 150 PCs per variable.
- **Bagging:** over λ ∈ {0.03, 0.1, 0.3} × k ∈ {75, 150}. R2 is the mean of the 6 rollouts.

The slot weights are unchanged: RH/T 0.15, U 0, V 0.10. The zoo a1, the U/V gate and the other members are those
of C19 (`t62_members.npz`).

## Candidates (`out/bh-t65-build/out/`)

| Zip | sha256 (zip) | Description |
|---|---|---|
| `C20r.zip` | fd9dcf189480f3afab04941093c92787a96ceb475fb7a1520e74543d0d42a0e9 | C19 with R replaced by R2; mean \|Δ\| vs C19: RH 0.672, T 0.065, U 0, V 0.064 |
| `C20r_m.zip` | ce170c2124da26d04b992f9e60f992d99a38bd3b1825d3e9027dc8d2d4b66cad | C20r + the C19m shift (RH −0.2534·D_RH, V +0.1102·D_V; D from the C19 members); 228 RH values clipped |

- **csv sha256:** C20r 4f9892ce…, C20r_m 3cf50fbb….
- **Sanity checks (both zips):** columns, ids, 646,800 rows, finite, no NaN, RH in [0, 100].

**Checks in `bh-t65-build`, all exact:**
1. C19 rebuilt from `t62_members.npz` is byte-identical to the C19.csv in C19.zip (csv sha256 b84a3320…).
2. The T58 R recomputed on the test period here (λ 0.03, 0 filled rows, no missing hours) has max |Δ| 0 vs the stored
   AR. C19 rebuilt with it is byte-identical too.
3. C19m rebuilt here is byte-identical to T63's C19m csv (sha256 509989b3…).

**R2 on the test period:** 0 rows filled, no missing hours. Mean |R2 − R|: RH 4.53, T 0.436, U 0.744, V 0.645.

## Validation analog (`out/bh-t65-val/out/t65_val.json`)

The reference is the C19 analog: V1 0.49785, VM 0.45104. Two reproduction checks pass:
- C19 − C18r = +0.00057 / +0.00106, the T62 values within 5e-6;
- R alone = T54 within 1e-6.

| vs the C19 analog | V1 gain | p5 | V1 blocks + | VM gain | VM p5 |
|---|---|---|---|---|---|
| **C20r** (R2, pre-registered) | **−0.00203** | −0.00393 | 1/6 | +0.00134 | −0.00039 |
| ablation tau30 (pooled fit, recency only, same bag) | −0.00025 | −0.00123 | 3/6 | +0.00096 | +0.00056 (6/6) |
| ablation hl (hour kernel only) | −0.00304 | −0.00517 | 1/6 | +0.00103 | −0.00073 |
| bag component k75 λ0.3 (the best component) | −0.00179 | −0.00367 | 2/6 | +0.00177 | −0.00004 |
| bag component k150 λ0.03 (the worst component) | −0.00397 | −0.00650 | 1/6 | −0.00005 | −0.00195 |

- **C20r per-variable Δr on V1:** RH +0.0063, T +0.0003, V +0.0015. RH carries the loss.
- **L94 verdict for C20r:** no pass. V1 gain, p5 and blocks all fail; the VM veto passes.

**Alone scores (V1 / VM):**

| Member | V1 | VM |
|---|---|---|
| R | 0.4067 | 0.3533 |
| R2 | 0.3463 | 0.3210 |
| R2 tau30 | 0.4055 | 0.3524 |
| R2 hl | 0.3381 | 0.3160 |

- **Day-error correlation with the C19 analog:** R2 0.741 / 0.720, R 0.829 / 0.800.

**Reading:** the hour-local transition fits are what hurts. Each fit sees about 30 effective days × about 5 hours
against about 900 features. 150 PCs hurt too, at every λ, and a larger λ is better. The pooled tau30 variant is close
to R but not better on V1. Rollout v2 is less correlated with the blend, but too weak to help. Nothing here was used
to change the candidate. These ablations are diagnostics.

## Kernels

| Kernel | Wall | What it does |
|---|---|---|
| `bh-t65-build` | 1.9 min | Checks 1-3, R2 on the test period, C20r and C20r+m |
| `bh-t65-val` | 6.5 min | Zoo fits for V1/VM, R, and R2 with its ablations, then the analogs |

```
bash train/exp/t65/kaggle_t65.sh build | val
bash train/exp/t65/kaggle_t65.sh status <slug>
bash train/exp/t65/kaggle_t65.sh fetch <slug> ['.*(\.json|\.log|\.txt|\.zip)$']
```
