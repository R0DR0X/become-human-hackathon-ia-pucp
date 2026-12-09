# T85: rollout fixes from the Opus audit (S41, S42)

**Result: no option passes the pre-registered rule (`PREREG.md`). No C27r / C27rm was built.**

The Opus audit (L138) raised two issues with the rollout member R:

- **The λ that ships was never measured.** C19/C20d ship R with λ = 0.03, the value the inner 14-day choice gives on the
  full data. The folds chose 0.1 (V1) and 0.3 (VM).
- **Exposure bias.** R is trained one step ahead and then run 23 steps.

Six options replaced R inside the C20d analog. Each was scored on V1, V2 and VM, in a full version and an RH/T-only
version. All fitting and scoring ran in private Kaggle CPU kernels (S25).

## Checks (all pass)

| | V1 | V2 | VM |
|---|---|---|---|
| C20d analog vs reference | 0.4983326 (Δ 0) | 0.4981375 (Δ 0) | 0.4514645 (Δ 0) |
| T58 λ (mine = `ar_member`) | 0.1 | 0.03 | 0.3 |
| max \|z − `ar_member`\| | 2.3e-13 | 9.9e-14 | 1.4e-13 |

The V1 and VM references come from bh-t78-val; the V2 reference is bh-t66-val add_tau10.

`bh-t85-build-smoke` tested the build code path only, with option DAg/rht, which was not chosen.

- It rebuilt C20d and C20dm, and both csv sha256 match the bh-t66-build csvs.
- Its full-data R reproduces the stored C19/C20d `AR` exactly: max |Δ| = 0, with λ 0.03.
- Its zips are **not candidates**: they were never downloaded and must not be submitted.

## Gains vs the C20d analog, full version

Each cell is RH/T gain g_RHT, then the per-variable gains (−Δr_v / 4) for RH / T / V. U is identical in every option.

| Option | V1 | V2 | VM |
|---|---|---|---|
| L003 | −0.00041 (−0.00020 / −0.00021 / +0.00003) | 0 (identical) | +0.00010 (−0.00004 / +0.00014 / −0.00026) |
| L01 | 0 (identical) | −0.00012 (−0.00010 / −0.00002 / −0.00003) | +0.00011 (−0.00008 / +0.00019 / −0.00006) |
| L03 | +0.00034 (+0.00015 / +0.00018 / −0.00005) | −0.00008 (−0.00023 / +0.00015 / +0.00003) | 0 (identical) |
| Lbag | +0.00008 (+0.00002 / +0.00006 / +0.00002) | +0.00002 (−0.00009 / +0.00011 / +0.00001) | +0.00017 (−0.00000 / +0.00017 / −0.00008) |
| Lvar | −0.00108 (−0.00087 / −0.00021 / +0.00008) | +0.00006 (−0.00011 / +0.00017 / +0.00014) | −0.00019 (−0.00012 / −0.00006 / −0.00009) |
| DAg (3 rounds) | −0.00064 (−0.00114 / +0.00049 / +0.00022) | −0.00057 (−0.00060 / +0.00003 / −0.00000) | +0.00073 (+0.00062 / +0.00011 / −0.00036) |
| DAg1 (diagnostic) | −0.00190 | +0.00042 | +0.00172 |
| DAg2 (diagnostic) | −0.00033 | −0.00177 | +0.00120 |

Total gains, V1 / V2 / VM:

| Option | V1 | V2 | VM |
|---|---|---|---|
| L003 | −0.00038 | 0 | −0.00016 |
| L01 | 0 | −0.00014 | +0.00005 |
| L03 | +0.00029 | −0.00005 | 0 |
| Lbag | +0.00010 | +0.00003 | +0.00009 |
| Lvar | −0.00099 | +0.00020 | −0.00027 |
| DAg | −0.00042 | −0.00057 | +0.00037 |

The RH/T-only versions have the same RH/T gains, with V unchanged.

### λ chosen per fold

| Fold | Lvar (λ for RH, T, U, V) | DAgger λ |
|---|---|---|
| V1 | 0.01, 0.1, 0.1, 0.3 | 0.03 |
| V2 | 0.03, 0.001, 0.03, 0.1 | 0.1 |
| VM | 1.0, 0.3, 0.3, 0.3 | 1.0 |

## Verdict

Condition 1 requires g_RHT ≥ +0.0001 on both V1 and V2. Every option fails it:

- **L03:** V1 +0.00034, but V2 −0.00008.
- **Lbag:** +0.00008 on V1 and +0.00002 on V2. It is positive on all three folds, but tiny and below the bar.

The VM veto never triggers.

## Reading

- **The λ mismatch is not a bug.** On each fold, that fold's own inner choice is close to the best fixed λ for that
  fold. No single λ wins across folds.
- **The inner choice follows data size.** V2, which has the most training days of the folds, picks 0.03, the same
  value as the full fit. So the shipped 0.03 is consistent with the procedure.
- **Per-variable λ is noisy.** Its per-block choices jump around, and it loses RH on V1.
- **DAgger is unstable across rounds.** Its V2 RH/T gain goes +0.00042, −0.00177, −0.00057 over rounds 1-3. It
  helps May (VM RH) and hurts June RH.

## Kernels and run times

| Kernel | Type | Wall |
|---|---|---|
| `bh-t85-val-smoke` | CPU, 3 GFS groups | 4.4 min |
| `bh-t85-val` | CPU | 9.1 min |
| `bh-t85-build-smoke` | CPU, code path DAg/rht, not a candidate | 1.8 min |

## Files

- `PREREG.md`: the pre-registration.
- `t85_lib.py`:
  - the vectorised T58 rollout;
  - the per-block λ ridge;
  - DAgger;
  - the judge.
- `t85_val.py`: kernel `bh-t85-val`.
- `t85_build.py`: kernel `bh-t85-build`.
- `kaggle_t85.sh`: `val | build | status | fetch`.
- `out/bh-t85-val/out/t85_val.json`: all the numbers.

```
bash train/exp/t85/kaggle_t85.sh val            # SMOKE=3 for the code path
OPTION=Lbag VERSION=full bash train/exp/t85/kaggle_t85.sh build   # only if an option had passed
```
