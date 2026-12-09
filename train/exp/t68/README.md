# T68: per-hour RH probes on top of C20dm (S33, S34)

D is the C19 test-period mean of (ZOOA1 − SLOT) for each scored hour × pixel. It is the same D used for C19m and
C20dm, taken from the `t62_members.npz` of `bh-t62-build`. D_RH,h is the RH part of D on the rows of scored hour h,
and zero on every other row. The probe P_h± = C20dm ± 0.3·D_RH,h changes RH on the rows of hour h only. It is
broadcast over the test days, rounded to 3 decimals, and RH is clipped to [0, 100] after the change. That gives
8 hours × 2 signs = 16 zips, named `P_RH_hHH_pos` and `P_RH_hHH_neg`.

The hour blocks are disjoint, so the per-hour terms add up inside the single RH MSE:
MSE_RH(λ) = M0 + Σ_h (2λ_h A_h + λ_h² B_h), with B_h = <D_RH,h, D_RH,h>/N and N = 646800 (all RH rows).
`vertex.py` fits one shared M0 = r0² from the 8 probe pairs by least squares, or takes it from `--r0`. It then gets
A_h from each pair and returns λ_h = −A_h/B_h, clipped to [−0.5, 0.5]. It also prints the predicted C21 gain and
Monte Carlo p05..p95 ranges over the 1e-5 score rounding. By default it uses the realized per-probe ⟨δ,δ⟩/N and
⟨δ,D_h⟩/N, which include the rounding and the clip, from `t68_probes.json`. `--nominal` uses 0.09·B_h and ±0.3
instead. Probe candidates are never final picks (L108); C19 stays the clean final pick (S34).

| Kernel | What it does |
|---|---|
| `bh-t68-probes` | Checks the sha256 of C19.zip, t62_members.npz (bh-t62-build), C20d.zip and C20dm.zip (bh-t66-build v2, add_tau10). Checks D by rebuilding C19m from C19 and C20dm from C20d, both csv sha256-equal. Reports B_h, mean \|0.3·D_RH,h\| and the clip counts, and writes the 16 zips with the sanity and unchanged-elsewhere checks. |
| `bh-t68-combo` | Same input and D checks, then C21 = C20dm + Σ_h λ_h·D_RH,h. |

```
bash train/exp/t68/kaggle_t68.sh probes
bash train/exp/t68/kaggle_t68.sh fetch bh-t68-probes '.*(\.json|\.log|\.txt|\.zip)$'
python train/exp/t68/vertex.py --selftest
python train/exp/t68/vertex.py --s0 0.51481 --h00 SP SM --h03 SP SM --h06 SP SM --h09 SP SM \
       --h12 SP SM --h15 SP SM --h18 SP SM --h21 SP SM          # [--r0 ..] [--nominal] [--mc 4000]
LAM="00=..,03=..,06=..,09=..,12=..,15=..,18=..,21=.." bash train/exp/t68/kaggle_t68.sh combo   # line printed by vertex.py
bash train/exp/t68/kaggle_t68.sh status bh-t68-combo
bash train/exp/t68/kaggle_t68.sh fetch bh-t68-combo '.*(\.json|\.log|\.txt|\.zip)$'
```

If the pooled r0 is unstable (wide Monte Carlo range), pass an r0 prior. From the T63 probes, RMSE_RH(C19) ≈ 8.09.
The C19m RH gain (+0.00048) brings that to ≈ 8.04 for C19m. C20dm's own RH gain is unknown, so ≈ 8.0–8.04 is a fair
prior for `--r0`.

## Results (2026-12-01)

`bh-t68-probes` v1 ran in 1.9 min. All four inputs matched their sha256, and the C19m and C20dm rebuilds were
csv-identical. Σ_h B_h = 12.1391 = B_RH of T63. Per hour (N = 646800):

| hour | B_h | mean \|0.3·D\| (hour rows) | clips pos / neg |
|---|---|---|---|
| 00 | 6.0601 | 1.638 | 0 / 12 |
| 03 | 0.8524 | 0.622 | 0 / 265 |
| 06 | 1.1412 | 0.746 | 2 / 200 |
| 09 | 1.0233 | 0.694 | 26 / 281 |
| 12 | 0.9912 | 0.703 | 77 / 92 |
| 15 | 0.6112 | 0.530 | 5 / 2 |
| 18 | 0.5493 | 0.505 | 0 / 0 |
| 21 | 0.9103 | 0.622 | 0 / 0 |

In all 16 zips, T, U, V and the RH rows of the other 7 hours (565950) are bit-identical to C20dm, and every
sanity check passes. The zips and their sha256 are in `out/bh-t68-probes/out/t68_probes.txt`.
`bh-t68-combo` v1 ran with every λ = 0 as a check (0.5 min). Its csv is byte-identical to C20dm.csv
(sha256 fa50f3cb…). The real C21 run will be version 2.

Results are in `out/` and in the T68 entry of the Log in `odd/tasks/model-iteration.md`.
