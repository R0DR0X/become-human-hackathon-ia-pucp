# T58: the rollout member in its own blend slot of the C18a analog (S29, S30)

**Result: no pass (L94). No C18r was built.**

The rollout member R (T54 (a), the linear PC-space rollout from the 00 UTC frame) got its own slot in the C18a analog,
with per-group weights chosen by leave-one-block-out. Against the C18a analog it gains:

- **V1 +0.00115** (p5 −0.00048, P>0 0.88, 4 of 6 blocks positive);
- VM +0.00193 (p5 +0.00051).

Three of the four V1 checks fail. All fitting and scoring ran in private Kaggle CPU kernels. This PC only edited code,
uploaded the Da validation files, pushed kernels and downloaded the JSON and logs (S25).

## Pre-registration

`PREREG.md` was written before any T58 scoring. In short:

- **Members:** [ens, Da, zoo5, LGBr, R], plus the 00 UTC model with the C17b alphas.
- **Reference, the C18a analog:** RH .275/.275/.45/0/0, T .20/.20/.45/.15/0, U .275/.275/.30/.15/0,
  V .275/.275/.35/.10/0.
- **Candidate:** for each group g, (RH, T) and (U, V), W_v = [(1 − w_g) · C18a_v, w_g].
- **Grid:** w_g ∈ {0.10, 0.15, 0.20}.
- **Weight choice:** leave one block out over the 12 five-day blocks of V1 + VM. The objective is pooled over the other
  11 blocks; ties go to the smaller weight. The build weights would be the argmin over all 12 blocks.
- **Rule:** L94, applied to the LOBO prediction against the C18a analog.

## Checks (all pass)

| | V1 | VM |
|---|---|---|
| C17b analog vs t41 | +1.0e-5 (0.49443) | +1.8e-5 (0.44692) |
| C18a analog vs T51 C17b_Da | +7.8e-6 (0.49613) | +1.7e-5 (0.44805) |
| R alone vs T54 | −1.0e-6 (0.40670) | −2.2e-6 (0.35331) |
| Gram SSE vs materialised C18a analog (relative) | 1.1e-8 | 1.5e-8 |
| Self-test, w = 0 | gain 0 exactly | gain 0 exactly |

- R used λ 0.1 on V1 and 0.3 on VM, the same as T54.
- No scored rows were filled with zoo5. One VM hour was missing in the rollout and reused the nearest row, as in T54.

## Result

**Weights chosen.** Every one of the 12 held-out blocks chose **RH/T 0.15, U/V 0.10**, and so did the all-12-block fit.

Pooled objective on all 12 blocks:

| Group | 0.10 | 0.15 | 0.20 |
|---|---|---|---|
| RH/T | 0.39553 | **0.39516** | 0.39542 |
| U/V | **0.65943** | 0.66031 | 0.66182 |

The U/V optimum sits at the lowest grid point.

| LOBO vs C18a analog | V1 | VM |
|---|---|---|
| Score (reference) | 0.49728 (0.49613) | 0.44998 (0.44805) |
| Gain | **+0.00115** | +0.00193 |
| p5 (P>0) | **−0.00048** (0.876) | +0.00051 (0.988) |
| Δr RH / T / U / V | −0.0032 / −0.0011 / +0.0005 / −0.0008 | −0.0022 / −0.0053 / +0.0022 / −0.0025 |
| 5-day blocks | +0.0014, +0.0039, +0.0014, +0.0009, **−0.0002, −0.0008** (4/6) | −0.0007, +0.0021, +0.0016, +0.0005, +0.0056, +0.0015 |

**L94 checks:**
- V1 gain ≥ +0.0015: **fail**;
- p5 > 0: **fail**;
- ≥ 5 of 6 blocks: **fail**;
- VM veto: pass.

**Verdict: no pass**, so there is no build and no C18r.

### Diagnostics (fixed weights, not used for the decision)

| RH/T \ U/V | 0.10 | 0.15 | 0.20 |
|---|---|---|---|
| 0.10 | V1 +0.00112 (p5 −0.00013, 5/6) · VM +0.00162 | +0.00075 · +0.00112 | +0.00011 · +0.00027 |
| 0.15 | +0.00115 (p5 −0.00048, 4/6) · +0.00193 | +0.00078 · +0.00144 | +0.00014 · +0.00059 |
| 0.20 | +0.00086 · +0.00195 | +0.00048 · +0.00145 | −0.00016 · +0.00060 |

- No grid point reaches +0.0015 on V1.
- U always gets worse, by about +0.0005 r on V1 and +0.002 on VM.
- R helps RH and T in its own slot.
- **Error correlation of R:**

  | | V1 | VM |
  |---|---|---|
  | Day-mean, vs the C18a analog | 0.784 | 0.760 |
  | Day-mean, vs Da | 0.727 | 0.712 |
  | Raw, vs the C18a analog | 0.826 | 0.817 |

- **Compared with T54 (R as 1/6 of the zoo slot, against C17b):** the gain rises from +0.00085 to +0.00115 on V1, but
  the bootstrap gets wider. Most of the extra weight goes onto U, where R is worse than the blend.

## Kernels and compute

| Kernel | Type | Wall | Notes |
|---|---|---|---|
| `bh-t58-val-smoke` | CPU, 4 cores | 1.8 min | 3 GFS groups, code path only |
| `bh-t58-val` | CPU, 4 cores | 3.0 min | 1.06 GB peak RSS |

That is about 0.08 kernel-hours, or about 0.32 CPU-hours.

Private dataset **`bh-t58-da`** (27 MB) holds byte copies of the 3 Da seeds' V1/VM validation files used by T51/T52:
`T47Da_<fold>_s{0,1}` and `T51Da_<fold>_s2`, each with its JSON. Their sha256 values are in `da_sha256.json`.

## Files

- `PREREG.md`: the pre-registration.
- `t54_lib.py`: a byte copy of `train/exp/t54/t54_lib.py` (sha256 22125e2a…).
- `t58_lib.py`:
  - the T54 (a) rollout as a function, `ar_member`, used for the folds and for the test period;
  - the slot weights and coefficients;
  - the LOBO weight choice.
- `t58_val.py`: kernel `bh-t58-val`.
- `t58_build.py`: kernel `bh-t58-build`. It was written but never pushed, because the rule did not pass. It refuses to
  run unless `bh-t58-val` passed.
- `kaggle_t58.sh`: `val | build | status | fetch`.
- `upload_da.sh`: the `bh-t58-da` upload.
- `out/bh-t58-val/out/t58_val.json`: all the numbers, plus the smoke run and the logs.

```
bash train/exp/t58/kaggle_t58.sh val      # then: status bh-t58-val / fetch bh-t58-val
```
