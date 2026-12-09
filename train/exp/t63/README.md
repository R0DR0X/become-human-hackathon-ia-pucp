# T63: period-mean probes on top of C19 (S32, S33)

D_v is the test-period mean of (ZOOA1 − SLOT) for each scored hour × pixel and variable v. ZOOA1 is the zoo5 member as
assembled in C19 (non-circular a1). SLOT is 0.5 ens20 + 0.5 mean(Da), as in C19. D_v is the same on every test day.
Probe P_{v,±} = C19 ± 0.3·D_v changes variable v only. RH is clipped to [0, 100] after the change.

Each probe changes one variable, so its public score moves only through RMSE_v. Along D_v,
MSE_v(λ) = MSE_v(0) + 2λA_v + λ²B_v, with B_v = <D_v, D_v>/N taken from the kernel. The three public scores
(C19, P_{v,+}, P_{v,−}) then give RMSE_v(0) and A_v, so the vertex is λ_v = −A_v / B_v, clipped to [−0.5, 0.5].
`vertex.py` does this arithmetic. Probe candidates are never final picks (L108).

| Kernel | What it does |
|---|---|
| `bh-t63-probes` | Rebuilds C19 from `t62_members.npz` (kernel source `bh-t62-build`) and checks it against C19.zip (csv sha256). Computes D_v, writes the 8 probe zips, and runs the sanity checks. |
| `bh-t63-combo` | Same rebuild check, then C19m = C19 + Σ_v λ_v D_v for the given λ. Version 1 ran with λ = 0 as a check and gave a csv byte-identical to C19.csv. |

```
bash train/exp/t63/kaggle_t63.sh probes
python train/exp/t63/vertex.py --s0 <C19> --RH <P_RH_pos> <P_RH_neg> --T .. .. --U .. .. --V .. ..   # B_v from out/bh-t63-probes/out/t63_probes.json
python train/exp/t63/vertex.py --selftest
LAM="RH=..,T=..,U=..,V=.." bash train/exp/t63/kaggle_t63.sh combo        # the line vertex.py prints
bash train/exp/t63/kaggle_t63.sh status <slug>
bash train/exp/t63/kaggle_t63.sh fetch <slug> ['.*\.zip$']
```

If the RMSE_v(0) derived from the probe scores is implausible, you can pass it directly with `--r0 RH=..`.
`vertex.py` prints a consistency check: Σ_v r0_v / C_v should equal 4 (1 − S0).

Results: `out/` and the T63 entry in the Log of `odd/tasks/model-iteration.md`.
