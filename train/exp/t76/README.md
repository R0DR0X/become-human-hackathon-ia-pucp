# T76: V1-led constrained re-weighting of all families (S37)

The rules are in `PREREG.md`, which was written before any scoring. For each variable the blend uses non-negative weights
that sum to 1 over [ens20, Da3, D3, zoo (a1 + add_tau10, as in C20d), LGBr, rollout]. The 00 UTC model and its alphas
are fixed, and the U/V distance gate is generalised to the net slot. The weights are fitted on V1 by least squares with
a ridge prior toward the C20d weights. λ per variable is chosen by leave-one-block-out (LOBO) over the 6 V1 blocks. The
honest estimate is the nested LOBO. VM is used only as a veto.

**Result:** the build rule passes. The nested LOBO V1 gain is +0.00138, above +0.0005, and the VM gain is −0.00103,
above −0.0015. C24 and C24m are built.

## Numbers vs the C20d analog

The C20d analog scores V1 0.4983326 (= t66, Δ 0.0) and VM 0.4514645. The C19 analog reproduces bh-t62-val with Δ 0.0.

| Estimate | V1/VM gain | p5 | blocks + | dr RH, T, U, V (×1e-3) |
|---|---|---|---|---|
| **nested LOBO V1 (honest)** | **+0.00138** | +0.00004 | 5/6 (block 0: −0.0030) | +0.54 +1.54 −3.42 −4.20 |
| LOBO V1 at the chosen λ | +0.00197 | +0.00101 | 5/6 | −0.17 −0.05 −3.43 −4.24 |
| in-sample V1 (W\*) | +0.00245 | +0.00150 | 6/6 | −0.42 −0.32 −4.42 −4.66 |
| **VM (veto)** | **−0.00103** | −0.00196 | 1/6 | +1.83 −0.03 −0.78 +3.07 |

The L94 rule (V1 ≥ +0.0015) does not pass on the nested number: +0.00138, so p5 > 0 and 5/6 blocks are positive, but
the gain is below +0.0015. L94 predicts a public effect of 0.85 × 0.00138 ≈ +0.0012 vs C20d.

The whole gain is wind. RH and T lose out of sample: the LOBO picks λ = 1 for them, close to the prior, and the nested
estimate is still slightly negative.

## Weights W\* vs C20d

| v | λ | ens | Da | D | zoo | LGBr | R |
|---|---|---|---|---|---|---|---|
| RH | 1 | 0.239 (0.234) | 0.242 (0.234) | 0.013 (0) | 0.355 (0.383) | 0 (0) | 0.151 (0.15) |
| T | 1 | 0.163 (0.17) | 0.171 (0.17) | 0.007 (0) | 0.399 (0.383) | 0.127 (0.128) | 0.133 (0.15) |
| U | 0 | 0 (0.275) | 0.100 (0.275) | 0.530 (0) | 0.315 (0.30) | 0.029 (0.15) | 0.025 (0) |
| V | 0 | 0 (0.248) | 0 (0.248) | 0.582 (0) | 0.347 (0.315) | 0 (0.09) | 0.071 (0.10) |

The values in parentheses are the C20d weights.

Nested λ per outer block:

| v | blocks 0–5 |
|---|---|
| RH | 0.1, 1, 1, ∞, 1, 1 |
| T | 0, ∞, ∞, ∞, ∞, ∞ |
| U | 0.001, 0, 0, 0, 0, 0 |
| V | 0, 0, 0, 0.001, 0, 0 |

For U and V the fit moves the net slot almost entirely to D. This matches T71: D wins June wind and loses May, which is
the VM −0.00103.

## Candidates (`out/bh-t76-build/out/`)

**Rebuild checks** (same kernel):
- C19 csv b84a3320… = C19.zip.
- C20d csv 16bc8762… = t66.
- C20dm csv fa50f3cb… = `t66/out/bh-t66-build-add_tau10/out/C20dm.zip`, with 240 RH values clipped.
- The generic 6-member path at the C20d weights matches C20d with max |Δ| 0.001 (one 3-decimal rounding step).

**C24.zip**, sha256 `71ad70041c4d465672907aeb9622b9d3194e970d60a76ae0391ac059cd7ed8aa`:
- What it is: C20d with W\*.
- Mean |Δ vs C20d|: RH 0.097, T 0.008, U 0.105, V 0.102.

**C24m.zip**, sha256 `891b92fa45cf8829b24dad1a7ffbd1cf5047a997ec614e6e5752fd1a53bf851d`:
- What it is: C24 plus the C19m shift (λ RH −0.2534, V +0.1102, D from the C19 members).
- 246 RH values clipped.
- Mean |Δ vs C20dm|: the same as for C24.

Sanity checks pass for both.

## Kernels (private, CPU)

| Kernel | What | Wall |
|---|---|---|
| `bh-t76-eval` | C19 and C20d analogs, Gram-path checks, LOBO, nested LOBO, W\*, VM | 7.0 min |
| `bh-t76-build` | C19, C20d and C20dm rebuild checks, generic check, C24, C24m | 1.4 min |

```
bash train/exp/t76/kaggle_t76.sh eval | build
bash train/exp/t76/kaggle_t76.sh status <slug>
bash train/exp/t76/kaggle_t76.sh fetch <slug> ['.*(\.json|\.log|\.txt|\.zip)$']
```
