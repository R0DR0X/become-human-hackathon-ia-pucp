# T66: dry-regime zoo member on the V2 fold (S32, T61 option 3)

The rules are in `PREREG.md`, written before any scoring. DRY_x is zoo5 a1 refitted with extra weight on the training
rows from the dry onset (2024-05-26) on. The weight is one of w3, w10, tau10 or tau20. DRY_x enters the C19 zoo slot
either as a 6th member (`add_x`) or as the whole slot (`rep_x`). The config is chosen by the V2 gain over the C19
analog, with V1 as a veto at −0.0005. Per S32 the result is reported but does not gate.

| File | What it does |
|---|---|
| `t66_lib.py` | `member66`: the zoo43 a1 / zoo.member fit with several extra row-weight variants in one pass. `e = 1` gives the C19 member exactly. Also the config zoo and the choice rule. |
| `t66_val.py` | Kernel `bh-t66-val`. C19 analog vs the 8 configs on V2 (train ≤ Jun 15, validate Jun 16-30) and V1. The V2 U-Net slot and LGBr are the V1-fold predictions, because no V2 U-Net predictions exist. The zoo, 00 UTC model, rollout and gate are refitted on ≤ Jun 15. |
| `t66_build.py` | Kernel `bh-t66-build`. Rebuilds C19 and C19m from the bh-t62-build members (sha256 checks), refits the zoo on all training days, and writes C20d.zip and C20dm.zip (C20dm = C20d+m) with sanity checks. |
| `kaggle_t66.sh` | Pushes the kernels (`val`, `CONFIG=... build`), plus `status <slug>` and `fetch <slug> [pattern]`. |

Results are in `out/` and in the T66 entry of the Log in `odd/tasks/model-iteration.md`.
