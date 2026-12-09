# T75: hour-local LightGBM (S37)

The rules are in `PREREG.md`, which was written before any T75 scoring. The reference is the C19 analog of
`t74_val.py`. `bh-t75-val` reproduces it exactly (V1 0.497853, VM 0.451038, Δ 0). The build gate is V1 ≥ +0.0005
and VM ≥ −0.0015.

| File | What it does |
|---|---|
| `t75_lgb.py` | LGBh boosters: one per scored hour 03-21 UTC and per variable (T, U, V). Gaussian hour weights with σ 1.5 and \|Δh\| ≤ 2, 00 UTC rows excluded. Target Y − (GFS + hour × pixel bias). 216 features (LGBr set with lags −2..2, no ridge columns). LGBr hyperparameters, seed 0. |
| `t75_val.py` | Kernel `bh-t75-val`. Scores ADD (LGBr slot = 0.5 LGBr + 0.5 LGBh at 03-21 UTC) and REP (slot = LGBh) vs the C19 analog. |
| `t75_build.py` | Kernel `bh-t75-build`. Rebuilds C20d and C20dm with sha256 checks, then builds candidates C25a*/C25r* for the passing uses. Never run, since nothing passed. |
| `kaggle_t75.sh` | Modes `lgb`, `lgbsmoke`, `val`, `USES=... build`, `status`, `fetch`. |

## Kernels (private Kaggle CPU, 4 cores)

| Kernel | Wall time |
|---|---|
| `bh-t75-lgb-smoke` | 1.8 min |
| `bh-t75-val-smoke` | 2.3 min |
| `bh-t75-lgb-v1a` (V1 03-12 UTC) | 98.6 min |
| `bh-t75-lgb-v1b` (V1 15-21 UTC) | 75.9 min |
| `bh-t75-lgb-vma` | 39.5 min |
| `bh-t75-lgb-vmb` | 25.6 min |
| `bh-t75-val` | 4.9 min |

The two smoke outputs only test the plumbing. Their scores mean nothing.

## Results (bh-t75-val; gains vs the C19 analog)

| Use | V1 gain (p05, blocks +) | VM gain (p05, blocks +) | Gate | L94 |
|---|---|---|---|---|
| ADD | +0.00032 (−0.00026, 3/6) | −0.00071 (−0.00095, 0/6) | **no pass** | no |
| REP | +0.00021 (−0.00097, 3/6) | −0.00164 (−0.00213, 0/6) | **no pass** | no |

Per-variable dr (r/C, negative is better):

| Use | Fold | T | U | V |
|---|---|---|---|---|
| ADD | V1 | +0.00016 | −0.00044 | −0.00100 |
| ADD | VM | +0.00304 | −0.00063 | +0.00044 |
| REP | V1 | +0.00106 | −0.00021 | −0.00168 |
| REP | VM | +0.00647 | −0.00090 | +0.00102 |

Standalone RMSE at 03-21 UTC (T, U, V):

| Fold | LGBr | LGBh |
|---|---|---|
| V1 | 0.971, 1.770, 1.657 | 0.994, 1.798, 1.648 |
| VM | 1.026, 1.866, 1.674 | 1.159, 1.874, 1.725 |

LGBh is worse than LGBr on T in both folds, and badly so in May. It helps V and U slightly in June. On the inner
early-stopping windows the boosters improve a lot on the GFS + bias base, but that base is far weaker than the FBn3
ridge base that LGBr corrects. The hour-local split does not make up for losing the ridge base and the 24× fewer
effective hours per booster. No candidate was built.
