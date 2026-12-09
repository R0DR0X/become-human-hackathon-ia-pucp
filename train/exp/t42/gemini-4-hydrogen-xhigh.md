### 1. Realistic Ceiling and What the 0.52+ Teams Are Doing

**Honest ceiling (official data only, rule 7c):**
* **0.60 is physically impossible.** Reaching 0.60 from `C15c` (`0.51103`) requires $\sum r_v$ to drop from $1.956$ to $1.600$—an **18.2% average RMSE cut (~33% MSE cut) across all four variables**. Even a perfect oracle removing the *entire* fold `hour × pixel` seasonal bias (`+0.036` on V1, T28) only puts you around `~0.529` on V1 (`~0.545` public). By T39’s measurements, `67–71%` of `U/V` error variance sits below 30 km (`47–50%` below 15 km), where truth anomalies decorrelate in hours (`3 h` autocorr `0.33–0.44`) and both model families explain only `8–18%` on June and `≤0%` on May. Deterministic conditional-mean downscaling from `0.25°` surface fields hits a hard sub-grid internal-variability floor.
* **0.53 is the upper edge of variance + ideal execution, not a baseline target.** Moving from `0.511` to `0.520–0.525` requires a **1.8–2.9% average RMSE reduction** (~3.5–5.7% MSE reduction). That *is* realistic (**~0.518–0.525 clean ceiling**, **~0.525–0.530** only if public-LB variance breaks in your favor).
* **Public vs. Private warning:** Public LB is ~10 days (`climatology = 0.09652` vs `0.078` on V1), while `L19`’s `C`-estimator put `ens20` at `~0.462` on the full 33-day test vs `0.49643` public. The private ~23 days are almost certainly higher-variance/harder than the 10 public days. Do not chase public noise.

**What SciTeX (`0.52543`), La FLDSMDFR (`0.52126`), and wslm (`0.51777`) are most plausibly doing differently:**
Notice SciTeX hit `0.51599` on *day 1* (`L24`) when you were at `0.48680`, then climbed monotonically (`0.516 → 0.519 → 0.523 → 0.525`). That is not 10-day luck alone. Under Rule 7a (*any public AI model allowed*) and 7c (*official data only*), the most plausible differentiators are:
1. **No wet-season drag inside their main neural models:** `55%` of `C15c` (`ens20`) still uses uniform Feb–Jun weights and a static Feb–Jun `bias(h, i, j)`—dragging wet-season convective `hour × pixel` structure into July—while `zoo` proved the older half of the training set scores `0.088` on June vs `0.356` for the recent half.
2. **Hour-aware / 24h-trajectory neural architecture + terrain physics:** Your `ens20` has no hour-specific output heads, almost no terrain derivatives (slope/aspect/Winstral $S_x$/multi-scale TPI), and no physical inputs ($T_d, q, \nabla\cdot\mathbf{u}, \zeta, -\mathbf{u}\cdot\nabla T$, daily DTR).
3. **Stronger nonlinear tabular models + pretrained AI backbones (Rule 7a):** Your single untuned `LGBr` alone (`0.4467 V1 / 0.4354 VM`) already beat `zoo8` alone (`0.4359 / 0.4050`), yet you never built CatBoost/XGBoost, never trained trees on `Y - OOF_zoo5`, and never ran `TabPFN-2.5` (`T7`) or a pretrained vision encoder. *(Caveat: if any top team used extra Open-Meteo pressure/cloud/soil variables or probed the 10 public days, rule 7c/7d and the 70% private split will filter them—especially given Kaggle is 35/100 of the final rubric vs 45/100 for the product.)*

---

### 2. Eight Concrete Untried Levers (Ranked by Expected Gain)

All validations keep strict temporal separation (`V1`: train Feb–May, eval June; `VM`: train Feb–Apr, eval May). Baseline reference: `C15c` (`V1 0.49301 / VM 0.44332`) or `C17b` (`0.49442 / 0.44690`).

#### 1. Recency-Adapted Multi-Head U-Nets (Fine-Tuned from `ens20` + Scored-Hour-Only Heads)
* **Mechanism:** Cuts the `11–17%` (June) / `23–38%` (May) `hour × pixel` period-mean error inside `ens20` (`55%` of `C15c`). `L13` (`SH5_v1`) failed (`-0.02`) because unbounded classifier density ratios $p/(1-p)$ collapsed $N_{\text{eff}}$; `T14` (`--hourembed 16`) used a single shared output head, uniform Feb–Jun weights, and Feb–Jun `bias`.
* **Exact recipe:**
  * *Inputs:* Existing `unet.py` channels + static `[HDIFF, slope, sin/cos aspect, TPI_9km]` + 8-dim hour one-hot at bottleneck.
  * *Target:* `Y - (gfs_to_wrf(X) + bias_rec(h, i, j))` where `bias_rec` uses bounded recency weights $w_d = \max(0.15, \exp(-\text{age}_d / 45\text{ d}))$.
  * *Model & training:* Fork `ens20` checkpoints (preserving full-season spatial filters) and replace the final `1×1` head with **8 separate `1×1` output heads** for `{00, 03, …, 21}` (only scored hours backprop loss, isolating `01–02 UTC` spin-up and `00 UTC` IC); fine-tune 15 epochs at `lr 2e-4 → 2e-5` with weights $w_d$ and `EMA 0.995`. Also train 4 fresh seeds from scratch with `w_d`. Blend 50/50 with `ens20` inside `C15c`/`C17b`.
* **Validation:** Age measured relative to May 31 (`V1`) / Apr 30 (`VM`); no test `X` or `Y` used.
* **Expected gain:** `+0.0020` to `+0.0045` (`V1/VM`).
* **Compute:** `~2.0` T4 GPU-h (V1, VM, full).
* **Main risk:** Over-weighting the final 2–3 weeks if `tau` is too small; flooring $w_d \ge 0.15$ and blending with `ens20` prevents blow-up.

#### 2. Multi-Family GBDT Ensemble (CatBoost + LightGBM + XGBoost) on `Y − OOF_zoo5` with Physics & Asymmetric Terrain
* **Mechanism:** `LGBr` (`T22b`) trained only one LightGBM on `Y − OOF_FBn3` with flat sample weights. Fitting on `Y − OOF_zoo5` forces trees to learn strictly **nonlinear meteorological interactions** (`zoo` and U-Net errors correlate `0.89–0.92`) without burning splits on linear slopes.
* **Exact recipe:**
  * *Inputs (tabular per scored pixel × hour, `03..21 UTC`):* `OOF_zoo5` predictions (all 4 vars), local & `3×3` GFS summaries, **moisture/stability** (`Td`, `T − Td`, specific humidity `q`), **advection/kinematics** (`−u·∇T`, `−u·∇q`, `∇·u`, `ζ`), **day clear-sky proxy** (`DTR = T_max − T_min`, `RH_max − RH_min`, `T(18) − T(12)`), **asymmetric orographic forcing** (`max(0, u·∇z)` vs `min(0, u·∇z)` at 3 km & 9 km, `|u|(u·∇z)`), **GFS cycle-seam jumps** (`X_t − X_{t−1}` at `06/12/18 UTC`), static (`DEM, HDIFF, slope, aspect, TPI_3/9/21km`), `hour`.
  * *Target:* `Y − OOF_zoo5` (5-block forward-expanding or fold-internal OOF, reusing `T31`/`T38` infrastructure).
  * *Model & training:* Train 3 diverse shallow GBDTs (CatBoost depth 5 `l2=10`, LightGBM `num_leaves=31, min_data_in_leaf=200`, XGBoost depth 5 `reg_lambda=20`) with recency weights `max(0.2, exp(-age/50 d))`. Blend weight `0.15–0.25` replacing `LGBr`.
* **Validation:** `zoo5` OOF computed strictly within `Feb–May` (`V1`) and `Feb–Apr` (`VM`); test GBDT blend at pre-registered weights `0.15 / 0.20` vs `C17b`.
* **Expected gain:** `+0.0020` to `+0.0040`.
* **Compute:** `~3 CPU-h` or `~0.6 T4 GPU-h`.
* **Main risk:** Memorizing `lat/lon/DEM` wet-season biases; enforce shallow trees, strong L2/min-leaf, and feature subsampling (`0.6`).

#### 3. Pretrained TabPFN-2.5 (+ TabM) In-Context Residual Models on `Y − OOF_zoo5`
* **Mechanism:** Targets the `~100` effective-day overfitting ceiling (`T39`) directly. Planned in `T7/R10` (`Pihrt 2026`) and allowed under Rule 7a, never executed. Unlike 8M-param CNNs, TabPFN-2.5 uses a pretrained Bayesian prior tailored to `≤10k`-row low-$N$ tabular regimes, cutting error correlation against `ens` and `zoo`.
* **Exact recipe:**
  * *Inputs:* Compact ~20 physical features (`OOF_zoo5` 4 vars, `T_d, q`, `u·∇z`, `T(18)−T(12)`, `DTR`, `−u·∇T`, `DEM, HDIFF, slope, TPI_9km`, `hour`, plus `ens20` OOF predictions if available—else omit `ens` to avoid `T38` mismatch).
  * *Target:* `Y − OOF_zoo5` at scored hours `03..21 UTC`.
  * *Model & training:* Cluster the `70×35` grid into 12–16 static geomorphological zones (Pacific coast, west slope tiers, Callejón valley, Cordillera crest, Conchucos east). For each `(zone, scored_hour)`, pass `~3,000–5,000` recent training rows as TabPFN-2.5 context (ensemble 4 context draws) and predict held-out/test rows. Complement with a lightweight `TabM` (batch-ensemble MLP with periodic numerical embeddings) trained across all rows with strong weight decay.
* **Validation:** Context drawn strictly from `Feb–May` (`V1`) / `Feb–Apr` (`VM`). Check runtime (`<15 min` on T4 for test).
* **Expected gain:** `+0.0015` to `+0.0035`.
* **Compute:** `~1.5 T4 GPU-h`.
* **Main risk:** Notebook inference latency if too many clusters/draws are used; keep `≤16 clusters × 7 hours` and check Kaggle runtime early.

#### 4. Run-Aware Causal Hour Kernel + Cycle-Seam Features in the Ridge Zoo (`zoo` v2)
* **Mechanism:** Fixes a hidden bug in `zoo5`/`zoo8`: circular hour weighting at `sig = 2 h` gives `00 UTC` (cold-start IC, 10× smaller residual!) `0.325` sample weight when fitting **`03 UTC`** and **`21 UTC`** (`dh = 3 h`, $\exp(-4.5/4) = 0.325$), and gives `01 UTC` spin-up jump `0.607` weight in `03 UTC`. Notice `21 UTC V` is the single worst cell on the entire board! Also adds the untested Open-Meteo `06/12/18 UTC` cycle-seam jumps (`L54 E2`) and consolidates `T37`’s actual winners (`N5t30`, `T15`) without its losers.
* **Exact recipe:**
  * *Inputs & features:* Keep `zoo5` (`HLc5, HLd_tau30, HLg_lag6, GLtau30, HLf_lag0`), replace/augment with `N5t30` and `HLc5_tau45`. For hours `12, 15, 18, 21 UTC`, add the local `3×3` mean assimilation jump at the preceding cycle boundary (`X(12)−X(11)` or `X(18)−X(17)`).
  * *Target & fit:* Same `Y − gfs_to_wrf(X)`, **strictly masking out `hour == 0` rows** (and testing masking `hour == 1` for `03 UTC`) using non-circular `|h_row − h|` on `1..23 UTC`, since `h00` overrides `00 UTC` anyway.
* **Validation:** Direct drop-in in `zoo37.py` on `V1` and `VM` vs `C17b` with paired 10-day bootstrap.
* **Expected gain:** `+0.0010` to `+0.0025` (essentially free).
* **Compute:** `~20 min CPU`.
* **Main risk:** Fewer rows near `03 UTC` and `21 UTC` after dropping `00 UTC`; tune `lam ∈ {0.03, 0.10, 0.20}` on `V1/VM`.

#### 5. 24-Hour WRF-Day Spatiotemporal Attention / Pretrained Vision-Backbone Network
* **Mechanism:** Models the coupled `00 → 21 UTC` evolution of each independent 24 h cold-start WRF run (morning heating driving 18–21 UTC valley winds and 30+ km `RH/T` regimes). `L22`’s ConvLSTM used 3-hour sliding windows without pretraining; `T30` fed 10–40 raw PCs to an overfit linear ridge; `R13` (Swin/Attention) was never built.
* **Exact recipe:**
  * *Inputs:* All 8 scored frames of one WRF day `(8, C_in, 70, 35)`—`X_interp`, static terrain + Winstral $S_x$, `Td, q, u·∇z, div, vort`, and **lead-time encoding** $h \in \{0,\dots,7\}$.
  * *Target:* `Y − (gfs_to_wrf(X) + bias_rec)` on `03..21 UTC`.
  * *Model & training:* Low-parameter (`~1.5–2.5M`) **pretrained ConvNeXt-Tiny / ResNet34 first-3-stages spatial encoder** (frozen/low-LR stage 1–2, Rule 7a) + lightweight **temporal self-attention across the 8 hours of the day** + skip-decoder, trained with **day-level Mixup** (`α = 0.3` across training days at matched hours to regularize ~100-day sample size), recency weights `max(0.15, exp(-age/50))`, dropout `0.25`, `wd 0.05`.
* **Validation:** 3 seeds on `V1` and `VM`, strictly day-blocked, zero future-WRF leakage.
* **Expected gain:** `+0.0015` to `+0.0035`.
* **Compute:** `~2.5 T4 GPU-h`.
* **Main risk:** Day-level overfitting on ~100 days (`U6` failure mode); mitigated by pretrained frozen early filters, low bottleneck dim (`96`), and day-Mixup.

#### 6. Scale-Separated Spatial Wiener Filter on Sub-15 km Day-to-Day Anomalies
* **Mechanism:** T39 proved `47–50%` of wind error variance is `<15 km` with `0.82–0.92` unexplained variance on `V1` and `1.10–1.24` on `VM` (meaning sub-15 km day-to-day predictions *add* variance!). Meanwhile `C10` (PCA `k=75` on *raw* fields) distorted the sharp 3 km static terrain mean, and `L17` temporal smoothing smeared `00 UTC` and diurnal edges. Shrinking *only* the `<15 km` **day-to-day spatial anomaly** preserves sharp 3 km topography while stripping unpredictable small-scale noise (Bayes MMSE optimal under low SNR).
* **Exact recipe:**
  * *Inputs:* Final blended prediction `P(d, h, i, j)` for `h ∈ {03..21 UTC}` (`00 UTC` untouched).
  * *Operation:* Subtract each model’s training/period `(h, i, j)` diurnal mean `M(h, i, j)` to isolate anomaly `A = P − M`. Split `A = A_coarse + A_fine` using a 2D Gaussian filter ($\sigma \in \{1.5, 2.5\}$ pixels $\approx 4.5\text{–}7.5$ km). Output `M + A_coarse + γ_v * A_fine` with shrinkage $\gamma_v \in [0.3, 1.0]$.
* **Validation:** Fit $\gamma_v$ on `V1` and evaluate out-of-sample on `VM` (and vice versa).
* **Expected gain:** `+0.0005` to `+0.0020`.
* **Compute:** `< 2 min CPU` on existing predictions.
* **Main risk:** Over-damping real localized winds if $\gamma_v$ is overfit to May (`VM` is much noisier than `V1`); clamp $\gamma_v \ge 0.6$ unless both cross-evals agree.

#### 7. Transductive Synoptic-Distribution Day Weighting (`R9` via Soft Mahalanobis ESS Weighting)
* **Mechanism:** `R9` (using legal `X_test` distribution statistics) was never tested properly—`L13` used unstable classifier density ratios, and `L29/L30` tried scalar shifts/trends. Test July (`RH=60.0, U=−0.87`) is substantially drier and windier than Feb–May; soft synoptic weighting extracts dry-spell days from *throughout* Feb–Jun (not just calendar age) while enforcing $N_{\text{eff}} \ge 50$ days.
* **Exact recipe:**
  * Represent each day $d$ by 4 domain-mean GFS scalars `[RH_mean, U_mean, V_mean, DTR]`, standardized on fold train. Compute target period vector $\bar{z}_{\text{target}}$ from `X_June` (`V1`), `X_May` (`VM`), or `X_test` (test). Weight days by $w_d \propto \exp(-\|z_d − \bar{z}_{\text{target}}\|^2 / (2\sigma_z^2)) \cdot \exp(-\text{age}_d/90)$, tuning $\sigma_z$ so $(\sum w_d)^2 / \sum w_d^2 \ge 50$. Feed $w_d$ into a `zoo_shift` ridge member and Lever 2’s GBDT.
* **Validation:** Strictly uses `X_June`/`X_May` only (zero label leakage).
* **Expected gain:** `+0.0005` to `+0.0020`.
* **Compute:** `~10 min CPU`.
* **Main risk:** In `VM` (`Feb–Apr → May`), wet Feb–Apr may lack May-like dry days; the $N_{\text{eff}} \ge 50$ floor guards against sample collapse.

#### 8. Compact Full-Resolution Dilated Spatial ResNet with Winstral Directional Exposure ($S_x$)
* **Mechanism:** `R19` (`Wind-Topo`) was never implemented. Cordillera Blanca slope winds depend nonlinearly on upwind blocking/shelter vs lee acceleration. A standard downsampling U-Net blurs 3 km relief and has `8.2M` params; a compact non-pooling dilated ResNet (`~350k` params) with precomputed Winstral $S_x(\theta_{\text{GFS}})$ channels injects explicit 3 km topographic exposure without 8M-param memorization.
* **Exact recipe:**
  * Precompute static 8-sector upwind max-slope exposure $S_x(\theta_k)$ over 3–12 km from `DEM`; interpolate dynamically at each pixel × hour along GFS wind direction $\theta(t)$.
  * *Inputs:* `X_interp` (`lags -1..+1`), $S_x(\theta)$, `u·∇z`, `TPI_3/9km`, `HDIFF`, `Td`, `q`, `hour`.
  * *Model:* 5 residual dilated-conv blocks at full `70×35` resolution (`width=48`, GroupNorm, no pooling), scored-hour heads, recency weights $w_d$.
* **Validation:** 3 seeds on `V1` and `VM`, blended with `C15c`/`C17b`.
* **Expected gain:** `+0.0010` to `+0.0025` (strongest on Pacific-slope `U/V` and `T`).
* **Compute:** `~1.5 T4 GPU-h`.
* **Main risk:** Low sub-15 km predictability ceiling may cap gains near `+0.001`; high value even just as `S_x` features inside Lever 2.

---

### 3. Mistakes and Premature Conclusions in the Log (with Evidence)

1. **Conflating smooth U-Net recency with density-ratio weighting (`T39` vs `L13`):**
   `T39` proved recency is the single largest data effect (`older half 0.088` vs `recent half 0.356` on V1) and traced `VM` U-Nets’ bad mean errors (`0.27 RH / 0.37 T` vs zoo `0.19 / 0.28`) to Feb–Apr training. Yet `T39` rated U-Net recency (`exp(-age/45 d)`) "High risk" citing `L13` (`SH5_v1`, `-0.02`). `L13` used unbounded logistic `p/(1-p)` importance weights, not smooth bounded recency or fine-tuning—leaving `55%` of `C15c` stuck in wet-season bias.

2. **Undetected `00 UTC` cold-start contamination inside `zoo5`/`zoo8` (`T28/T29/T37`):**
   `L54 E1` and `T25` showed `00 UTC` is an un-spun initial condition (`T RMS 0.12 K`, `U/V 0.04–0.05`) and separated `00 UTC` prediction into `h00.py`. However, `zoo` fits `03..21 UTC` using a **circular** hour kernel (`sig = 2 h`). At `h = 03 UTC` and `h = 21 UTC` (`dh = 3 h`), `exp(-0.5 * (3/2)^2) = 0.325`—meaning every `sig = 2 h` member of `zoo5` trains its `03 UTC` and `21 UTC` regressions using `00 UTC` IC frames at `32.5%` weight!

3. **Declaring `zoo` and wind-terrain interactions exhausted from `zoo20` dilution (`T37`):**
   In `T37`, adding one member to `zoo8` gave it only `1/9 × 0.35 = 3.9%` total weight (`N5t30` gave `+0.00052 V1`, `T15` `+0.00023/+0.00019`, `WTp` `+0.00015/+0.00004`), while `zoo20` averaged those winners with clear losers (`S3, MD3, RHtd, RHvp`) into `~0` net gain. Further, `T37` noted `S·slope/TPI` is collinear inside a *per-pixel linear* model—which proves terrain-wind interactions belong in pooled/GBDT/CNN models, not that they don't work.

4. **Over-generalizing `T31` and `T38` stacking failures:**
   `T31` failed (`-0.0361 V1`, RH bias `-4.1`) because 5-block OOF `zoo8` *interpolated* between adjacent dates (artificially lower training residual than held-out months), not because residual learning over `zoo` is flawed—use expanding-window causal OOF or direct `Y − GFS` with `OOF_zoo5` features. `T38` failed because `stack.py` reduced to `pool, own, no intercept`—literally re-running the cross-fitted per-hour×var linear reweighting already shown not to transfer in `L57`—without testing nonlinear or cross-pixel/cross-variable stacking.

5. **Abandoning `TabPFN-2.5` (`T7/R10`), `Wind-Topo` $S_x$ (`R19`), and `Swin/Attention` (`R13`) untested:**
   All three were explicitly planned (`T3`, `T7`), legally clear (`Rule 7a`), and directly address the exact bottlenecks later diagnosed in `T39` (~100-day $N_{\text{eff}}$ and steep Pacific terrain), yet zero runs appear in `L1–L76`.

6. **VM-skewed weight selection risk on `C17b` (`T39/T41`):**
   `VM` has only 6 U-Nets (`V1` has 15, test has 20) and `2–3×` larger wet-season bias (`23–38%` of MSE), heavily favoring any reduction in `ens` weight. `C17b`’s weights were hand-tuned across both folds and gained only `+0.0013 V1 (p5 = +0.0001)` over `C15a` (`C15c` itself actually scored `0.00007` *below* `C15a` on V1). Keep **one structurally distinct candidate** (`C15c` or a Lever 1+2 model) alongside any `C17b`-style blend for your final 2 private-LB picks.
