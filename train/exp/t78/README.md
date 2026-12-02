# T78: RH/T-only variants of C20d / C20dm (S37)

U and V are bit-identical to the base in every candidate. Only RH and T change.

| Candidate | Change |
|---|---|
| R20 | rollout slot weight for RH and T 0.20 (from 0.15), taken proportionally from the other slots (`t63_build.rollout_coef`) |
| R25 | the same at 0.25 |
| DT20 | dry zoo member `DRY_tau20` instead of `DRY_tau10` for RH and T (`(5 ZOOA1 + DRY_tau20) / 6` at 03-21 UTC) |
| R20DT20 | R20 and DT20 together |

| File | What it does |
|---|---|
| `t78_build.py` | Kernel `bh-t78-build`. Rebuilds C19, C19m, C20d and C20dm and checks each csv sha256 against the earlier builds (inputs: bh-t62-build and bh-t66-build v2). Then it writes `C20d_<X>.zip` (clean) and `C20dm_<X>.zip` (C20d_X plus the C19m shift). Each zip gets sanity checks, a U/V-identity check and its sha256. |
| `t78_val.py` | Kernel `bh-t78-val`. V1/VM analog (t66_val build, t62_val inputs). For each candidate it reports the gain over the C20d analog, broken down per variable (`-dr_v / 4`). |
| `kaggle_t78.sh` | Pushes the kernels (`build`, `val`), plus `status <slug>` and `fetch <slug> [pattern]`. |

Results are in `out/`. These numbers are information only and do not gate anything (S37).
