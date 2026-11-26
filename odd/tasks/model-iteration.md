# Model iteration · GFS → WRF 3 km downscaling

Iterate on the downscaling model until it reaches the best achievable Kaggle score, backed by research.
Branch: `feat/model-iteration`. The final deliverable is `train/submission_notebook.ipynb` plus weights in `models/`.

## Specs

- S1: "vamos interar hasta obtener el mejor resultado"
- S2: "investiga como hacer lo mejor posible investiga papers o investigaciones que hagan algo similar etc para mejora el modelo"
- S3: "dime cual es el plan de donde sacaste para poder mejorar" (each improvement is cited to a source)
- S4: The official metric is `1 − ¼·Σ RMSE_v / C_v`, with C = (25.360, 2.0652, 2.6776, 2.0876) for RH, T, U, V, scored at 00, 03, …, 21 UTC.
- S6: "vamos con los dos pre y de cero dale hazme feliz podemos tener dos maquinas tranqui" (run both a pretrained-weights track and a from-scratch track, on two machines in parallel)
- S5 (template rules): train only on official competition data; a reproducible `train/submission_notebook.ipynb` with fixed seeds and relative paths; weights in `models/`.

## Tasks

| ID | Specs | Task | Route | Commit |
|---|---|---|---|---|
| T1 | S4 | Validation harness with the official metric, temporal splits V1 (June) and V2 (Jun 16–30) | inline | |
| T2 | S1,S3 | Baselines: climatology, GFS interpolated, GFS + mean bias, per-pixel ridge (MOS) | inline | |
| T3 | S2,S3 | Deep research: papers and repos for WRF emulation and downscaling | explore | |
| T4 | S1 | Residual U-Net trained on Colab T4, with ablations | inline + Colab | |
| T5 | S1 | Ensemble and blend, then a Kaggle submission | inline | |
| T6 | S5 | `submission_notebook.ipynb` reproducible, plus weights | inline | |
| T7 | S1,S6 | Tabular track on a second Colab machine: LightGBM (from scratch) and TabPFN-2.5 (pretrained) residual models with the same output format as unet.py | worker | |

## Log

- L1 (user, 2026-11-25): "dale vamos interar hasta obtener el mejor resultado investiga como hacer lo mejor posible investiga papers o investigaciones que hagan algo similar etc para mejora el modelo dale completo dime cual es el plan de donde sacaste para poder mejorar y llegar al 0.999999"
- L2: A score of 0.999999 is not achievable. It would require predicting WRF exactly, and GFS at 27 km lacks the sub-grid information. Explained this to the user and set the target to the best possible leaderboard score.
- L3: The local baselines run was OOM-killed (the laptop has 7.5 GB RAM) and took down the user's terminals. Decision: all heavy compute runs on Colab T4 only. Baselines on V1 (June): climatology 0.078, GFS interpolated -0.128, GFS + bias(hour,cell) 0.304, per-pixel ridge MOS 0.334.
- L4 (user): "primero investiga como sacar el mejor puntaje mulpiples metodos y vamos probando todos una linea de investigacion y otra de pruebas y otra de investigacion de las pruebas ya lguien convergiendo todo te parece"
- L5 (user): "vamos con los dos pre y de cero dale hazme feliz podemos tener dos maquinas tranqui". Decision: machine 1 (Colab session `bh`) runs the from-scratch U-Net; machine 2 (Colab session `bh2`) runs the tabular track (LightGBM + TabPFN). Pretrained-weight submissions stay separate until the organizers confirm they are allowed.
- L6 (user): "bueno hay de 0,507 asi que toca ponernos las pilas". Leaderboard 2026-11-26 ~04:30 UTC: top 0.51599 (SciTeX), then 0.508, 0.506; 9 teams between 0.49 and 0.52 (likely a shared recipe). Target: > 0.52, then 0.55+.
- L7: The Colab CLI hung on the md5-check exec and no data reached the VM; free Colab refuses a second GPU session. Decision: both tracks run as private Kaggle GPU kernels (data already mounted): `bh-sweep1` (U-Net) and `bh-tabular1` (LightGBM + TabPFN), via `train/exp/kaggle_run.sh`.

## Research-backed plan (T3)

Ranked by expected impact. Each idea is tagged with its source.

| # | Technique | Source | Status |
|---|---|---|---|
| R1 | Strong linear/bias backbone; the network learns only the residual. Shallow CNNs can lose to per-node linear regression. | Höhlein 2020 https://arxiv.org/pdf/2008.12257 · Serifi 2021 (residual on interpolation, −58–64% MSE) https://www.frontiersin.org/journals/climate/articles/10.3389/fclim.2021.656479/full · Hernanz 2023 https://repositorio.aemet.es/handle/20.500.11765/15287 | in sweep 1 (target bias/clim/none) |
| R2 | Deep residual U-Net on inputs upsampled to the fine grid, dropout 0.1, random patch training, per-node target standardization | Höhlein 2020 (DeepRU) | partly in unet.py; patches/per-node std pending |
| R3 | Gradient boosting (LightGBM/XGBoost) on a long cell×hour table; feature = elevation difference; Bayesian tuning +15–24% | FMI XGBoost (−24–29% RMSE vs NWP) https://helda.helsinki.fi/server/api/core/bitstreams/3841cc9f-131f-4d14-a836-01fcd8df6dee/content · Schulz & Lerch 2021 https://arxiv.org/pdf/2106.09512v1.pdf · Pihrt 2026 https://doi.org/10.3390/s26041297 | pending (ensemble partner) |
| R4 | Wind: inputs speed, direction, TPI 500 m, curvature, and flow-dependent slope α = arctan(tan(slope)·cos(dir − aspect)); keep U/V outputs with MSE | Le Toumelin 2024 (RMSE 1.92→1.62) https://npg.copernicus.org/articles/31/75/2024/npg-31-75-2024.pdf | pending |
| R5 | T/RH: DEM early + late fusion; lapse-rate prior channel T + Γ·Δz (Γ ≈ −6.5 K/km) | Elevation fusion study https://ceur-ws.org/Vol-4128/paper6.pdf · Sha 2020 https://github.com/yingkaisha/JAMC_20_0057 | early fusion done; late fusion and lapse prior pending |
| R6 | Seasonal shift: no day-of-year inputs; validate on June; estimate the bias from recent weeks; no hard constraint to GFS | Baño-Medina 2020 https://gmd.copernicus.org/articles/13/2109/2020/gmd-13-2109-2020.pdf · Harder 2023 https://www.jmlr.org/papers/volume24/23-0158/23-0158.pdf | no-DOY done; recent-bias pending |
| R7 | Ensemble: 5–10 seeds + blend of CNN, GBM and the bias baseline | Schulz & Lerch 2021 · Weather4cast 2022 https://arxiv.org/abs/2212.02998 | pending (T5) |
| R8 | Optional gradient loss (sharpness); MSE stays the main loss for an RMSE metric | Serifi 2021 | low priority |

### Second pass: 2025–2026 work

| # | Technique | Source | Status |
|---|---|---|---|
| R9 | Season-shift recalibration using test-period GFS statistics (legal: test X is given): per-hour mean shift of inputs, per-pixel linear Δ on outputs; avoid full quantile mapping | Inference; Shifts challenge https://doi.org/10.48550/arxiv.2401.04144 | pending, validate on June |
| R10 | TabPFN-2.5 / TabPFN-KNN residual model (MAE 1.66→1.26 °C vs GFS) or LightGBM on all rows; ridge stacking with the U-Net | Pihrt 2026 https://doi.org/10.3390/s26041297 · https://huggingface.co/Prior-Labs/tabpfn_2_5 | LightGBM first; TabPFN needs a rules check (pretrained weights) |
| R11 | Temporal blocked-CV U-Net ensemble (month folds) + EMA/SWA + seeds | Kaggle practice | EMA done; folds pending (T5) |
| R12 | AdaBN / pseudo-label self-training on test GFS | NEO 2025 https://arxiv.org/html/2510.05635v2 | low priority |
| R13 | Hybrid U-Net with attention/Swin bottleneck as an ensemble member | SwinFSD 2025, MAELSTROM, TAUT 2025 https://www.mdpi.com/2072-4292/18/3/416 | later |
| R14 | Small-weight PSD/gradient loss for wind structure | Saccardi 2025 https://arxiv.org/abs/2510.13722 | low priority |
| — | Skip: diffusion/flow matching (raises RMSE), foundation models (Prithvi WxC, ORBIT-2, StormCast: heavy, mismatched inputs, may break the official-data rule) | PMRF https://arxiv.org/abs/2410.00418 · https://github.com/IBM/granite-wxc | rejected |

Open question for the organizers: are pretrained weights (e.g. TabPFN) allowed under "only official data"?

Gaps: no quantified seed-ensemble gain found; Wind-Topo, DEVINE 2023 and Sha 2020 full texts were unavailable.

## Experiments

| ID | Config | V1 score | RH | T | U | V | Source of the idea |
|---|---|---|---|---|---|---|---|
| B1 | GFS + bias(hour,cell) | 0.304 | 14.04 | 1.31 | 1.98 | 1.79 | GAIA Lab validation notebook |
| B2 | Per-pixel ridge MOS, lags -1..1 | 0.334 | 11.50 | 1.36 | 1.89 | 1.77 | Classical MOS |
| U1 | **B_lag5_bias**: residual U-Net over GFS+bias, lags −2..2, w48, 40 ep, EMA | **0.4556** | 9.45 | 0.93 | 1.66 | 1.53 | R1 + R2 (Höhlein, Serifi) |
| U2 | C_lag5_clim: same, residual over climatology (starter style) | 0.3875 | 11.17 | 1.29 | 1.70 | 1.56 | Starter. Confirms R1. |
| U3 | E_lag7_bias: lags −4..4 | 0.4542 | 9.41 | 0.94 | 1.67 | 1.54 | More lags: no gain. |
| L3 | lgbmx_b30_v1: bias from last 30 d | 0.3995 | 11.62 | 1.05 | 1.76 | 1.63 | R6 |
| L4 | lgbmx_b30w3_v1: + 3× weight last 30 d | 0.4037 | 11.45 | 1.04 | 1.77 | 1.61 | R6 |
| BL1 | Blend U1 + U3 + L4 (per-variable NNLS) | 0.4667 | 9.21 | 0.92 | 1.63 | 1.50 | R7 |
| L2 | lgbmx_v1: + large-scale GFS state, ±3 h wind lags | 0.3838 | 12.03 | 1.10 | 1.78 | 1.65 | R4 (wind context) |
| L1 | lgbm_v1: LightGBM residual over GFS+bias, 3M rows, trained Feb–May | 0.3775 | 11.78 | 1.09 | 1.86 | 1.67 | R3 (FMI XGBoost) |

### Kaggle public leaderboard submissions

| Submission | Public LB | Notes |
|---|---|---|
| lgbm_v1 | 0.33540 | First submission. LB < local V1 (0.3775); the starter goes the other way (local 0.34 → LB 0.43). |
| sample_submission (climatology) | 0.09652 | The public LB is a subset of the test: climatology is not 0 there. |
| lgbm_v1 RH/T/U + clim V | 0.32033 | So the model's V does beat climatology. |
| lgbmx_refit_full (refit on all days) | 0.42941 | Refit +0.018. |
| lgbmx_b30w3_refit_full (bias from last 30 d, 3× weight on last 30 d) | 0.42779 | Recency weighting helps V1 but not LB. Dropped. |
| **blend1**: U-Net B_lag5_bias_full (~83%) + lgbmx_refit_full (~17%) | **0.48680** | #14/27. V1 blend 0.4667. LB ≈ V1 + 0.02–0.045. |
| lgbmx_full (+wind context feats, trained Feb–Jun) | 0.41090 | +0.076 vs lgbm_v1. Confirms that June matters a lot. Predicted test T mean moved +2 K, so the bias drifts with the season. |
| probes (one var from lgbm, rest clim) | RH 0.19684, T 0.19348, U 0.12305 | Gain over clim in r units: RH −0.401, T −0.388, U −0.106, V −0.060. **Wind is the bottleneck.** Leaders (0.516) have a total gain of about −1.68 vs our −0.96. |

Probe algebra: with clim on public, Σ r_clim = 4(1−0.09652) = 3.6139. For a probe where only v comes from the model, r_model,v − r_clim,v = 4(1−probe) − 3.6139.
Hypothesis: training without June (the month closest to the dry season) costs a lot on LB. All final models must use split=full.
