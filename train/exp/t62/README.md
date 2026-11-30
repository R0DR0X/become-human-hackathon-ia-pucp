# T62: C19, a bundle of sub-bar positives on top of C18r (S32)

C19 = C18r with three changes. All three use pre-registered settings; nothing is tuned here.

1. **Rollout weight for U = 0.** RH/T stay at 0.15 and V at 0.10 (T58). U gets the C18a coefficients, so U's rollout
   share goes back proportionally to the other slots. T58 found that the rollout hurts U at every weight.
2. **Non-circular zoo5 (T43a variant a1).** The 4 hour-local members (HLc5, HLd_tau30, HLg_lag6, HLf_lag0) are refitted
   at 03..21 UTC with `train/exp/t43/zoo43.member43` mode a1. That mode uses the distance |hour − h| and leaves the
   00 UTC rows out of the fits. GLtau30 and the 00 UTC rows stay as in zoo5, as in T43a. Built-in check: a1 equals
   t29 at 09/12/15 UTC, so the new zoo5 must equal the notebook zoo5 at those hours.
3. **U/V distance gate (T54b).** Per test day, d is the Mahalanobis distance of the domain-mean interpolated GFS
   (U, V) from all training days. The U-Net slot weight becomes w0 − min(w0, κ·max(0, d − d0)), and zoo5 gets the
   difference. κ = 0.12 and d0 = 1.5. At 00 UTC the shift is scaled by 1 − α, as in `t54_lib.gate_coef`. The test d
   is checked against T54's stored `d_test` (`t54_dtest.json`).

Note on (2): T62's task line says "without 00/01 UTC rows". The T43 README defines variant a1 as dropping only the
00 UTC rows, and a2 as dropping both 00 and 01. L79's numbers (+0.00025 V1 / +0.00046 VM) belong to a1. This build
uses a1, the variant named in the task.

| Kernel | What it does |
|---|---|
| `bh-t62-build` | Runs the notebook pipeline (TARGET C17b, predict) as in `t60_build.py`, plus the AR rollout. It rebuilds C18r and checks it against `train/exp/t60/out/bh-t60-build/out/C18r.zip` (attached as kernel source `bh-t60-build`, sha256-checked). Then it builds C19 and runs the sanity checks. It also saves `t62_members.npz` with the scored-row members. |
| `bh-t62-val` | V1/VM analog of C19 vs the C18r analog, and of each change alone (noU, a1, gate). Inputs are the same as `t60_val.py`. For information only; it does not gate C19 (S32). |

```
bash train/exp/t62/kaggle_t62.sh build | val
bash train/exp/t62/kaggle_t62.sh status <slug>
bash train/exp/t62/kaggle_t62.sh fetch <slug> ['.*(\.json|\.log|\.txt|\.zip)$']
```

Results: see `out/` and the T62 entry in the Log of `odd/tasks/model-iteration.md`.
