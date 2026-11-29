Here is a candid, evidence-based assessment from your log and reports. Short version: **0.60 is impossible** under Rule 7c, **0.53 is very unlikely on the private LB**, and **0.520–0.525 is genuinely reachable**—not by adding more ridges to `zoo8`, which is saturated, but because **your neural half (`ens20`, 55% of `C15c`) has been frozen since L16 and is missing four major structural advantages** that you only discovered later.

---

### 1. Realistic Ceiling and What the 0.52+ Teams Are Doing

**The math of the gap:** Moving from `0.51103` (`C15c`) to `0.52543` (`#1 SciTeX`) reduces mean normalized RMSE $r_v = \text{RMSE}_v/C_v$ from `0.4890` to `0.4746`—a **−2.94% relative RMSE cut (≈ −5.8% MSE)**. By contrast, reaching **0.60** requires $r = 0.400$ (**−33% to −38% MSE**). Since 48–50% of U/V error variance sits below 15 km with 3 h autocorrelation `0.33–0.44` (unresolved 3 km WRF convective/topographic variability without upper-air forcing), and even a future-month oracle bias only adds `+0.036` on V1, **0.60 is physically unattainable with only 4 surface 0.25° GFS variables**.

**Realistic ceiling (Rule 7c compliant):** **~0.518–0.524 public LB** (private ceiling ~0.516–0.523). Pushing past 0.520 is realistic (roughly 25–40% odds if you rebuild the neural and GBDT tracks cleanly); 0.530 would require either external data or a lucky 10-day public draw.

**What the 0.518–0.525 teams are most plausibly doing:**
T28 and T39 jumped too quickly to "external GFS variables (Rule 7c violation) is the only explanation." While undisclosed external data is possible (and would fail Rule 7d reproducibility), **SciTeX hit `0.51599` on Day 1 (L6)** and climbed steadily (`0.51599 → 0.51938 → 0.52340 → 0.52543`), alongside four other teams at `0.513–0.521`. Four **legal** differences easily explain a +0.010 to +0.015 gap over `C15c`:
1. **Using the full `17×13` GFS grid (`221` cells, `~1.1°` lateral margin).** WRF pixels only map to ~40 interior GFS cells (T28 §2). Your `ens20` U-Nets operate on `gfs_to_wrf(X)` (`70×35` bilinear crop), **discarding 82% of the GFS grid**—including the Pacific marine layer, Amazonian inflow, and the lateral boundaries that force WRF D1/D2.
2. **Hour-specialized, non-00-UTC neural architectures + recency adaptation.** Every `+0.0145` gain you made since L24 (`0.4965 → 0.5110`) came from CPU linear/tree add-ons (`h00`, `zoo8`, `LGBr`), while `ens20` stayed a single-frame, hour-blind, unweighted Feb–Jun 2D U-Net (`0.94` pairwise error correlation).
3. **Decoupled variable modeling / metric-aligned loss.** Under plain normalized MSE, noisy U+V (`r² = 0.338 + 0.482`) hijack **74% of the U-Net's gradient**, starving RH and T—where each unit of MSE reduction pays **1.7×–2.0× more** in the RMSE metric.
4. **Public LB sampling variance (10 whole days).** A `±0.003–0.005` spread between structurally different dry-season calibrations on 10 July/August days is expected; some 0.518–0.521 scores may also include mild public-LB overfitting that will regress on the 23-day private split.

---

### 2. Eight Concrete Untried Levers (Ranked by Expected Gain)

All validation protocols below use **strictly causal fold statistics** (V1: train Feb–May, eval Jun; VM: train Feb–Apr, eval May; zero label leakage from held-out months), scored with `h00` applied post-blend at pre-registered fixed weights plus paired 10-day bootstrap. *Note: levers overlap (especially 1, 2, 3, 5); a realistic combined portfolio gain is **+0.006 to +0.013** (`~0.517–0.524` LB), not the arithmetic sum.*

#### 1. Dual-Grid (`17×13` + `70×35`) Hour-Specialized ConvNeXt-UNet with Recency Weighting
- **Mechanism:** Fixes `ens20`'s four blind spots simultaneously: restores the 181 dropped `17×13` margin cells (targeting the 29–58% ≥30 km error), ports `zoo8`'s `+0.010` hour-local slope discovery into a neural net via per-scored-hour heads, removes the 00 UTC cold-start discontinuity from training, and reduces the wet→dry period-mean drift (11–38% of MSE) via smooth recency weighting. Unlike `fam_a.py` (T13), it predicts the proven GFS+bias residual rather than climatology anomaly.
- **Recipe:**
  - *Inputs:* Coarse branch = full `17×13` GFS lags `−2..+2` (20 ch) + derived coarse fields (divergence $\nabla\cdot\mathbf{V}$, vorticity $\zeta$, $q$, $T_d$, 6 h cycle age `sin/cos(2π(h mod 6)/6)`). Fine branch = `gfs_to_wrf` lags `−2..+2` + static DEM, `HDIFF`, multi-scale TPI, slope, `sin/cos(aspect)`, coords.
  - *Target:* `Y − (GFS + bias_rec(hour, cell))`, where `bias_rec` is exponentially recency-weighted (`τ = 60 d`) shrunk 20% toward full-train bias.
  - *Model & Training:* Narrow 3-stage ConvNeXt encoder (32–48 ch) on `17×13` → `grid_sample` aligned to `70×35` + global FiLM conditioning → 3-level ConvNeXt-UNet (GroupNorm, 7×7 depthwise convs, DropPath 0.15) with **7 dedicated output heads** for `03, 06, …, 21 UTC`. Train on hours `02..23` only (exclude `00, 01 UTC`), routing each hour `t` to adjacent scored heads with non-circular Gaussian hour weights (`σ = 1.5 h`), sample weight `exp(−age/60)`, AdamW `wd=0.05`, cosine LR, EMA `0.999`, 35–40 ep.
  - *Validation:* 2 seeds on V1 and VM; blend as `0.30 ens20 + 0.30 dualnet + 0.30 zoo8 + 0.10 LGBr + h00` vs `C15c`.
- **Expected gain:** **+0.0035 to +0.0070**.
- **Compute:** ~2.0 T4 h (V1/VM 2-seed) + ~2.5 T4 h (6-seed full).
- **Main risk:** Overfitting the coarse branch on ~100 effective days; keep coarse encoder narrow (<500k params) and ablate `τ = 60` vs `∞` on both folds.

#### 2. Decoupled Thermo (`RH, T`) vs Wind (`U, V`) Neural Specialists + Unbiased Metric-Gradient Loss + Multi-Task Physics
- **Mechanism:** Differentiating the competition metric gives $\Delta\text{Score} \approx -\frac{1}{8}\sum_v \frac{1}{C_v^2 r_v}\Delta\text{MSE}_v$. With your V1 $r = (0.343, 0.408, 0.581, 0.694)$, plain normalized MSE (`1/C_v²`) lets noisy U+V generate **74% of the loss** even though cutting normalized MSE in RH or T yields **2.02× and 1.70× more Kaggle score** than V. Decoupling **Thermo** (high SNR, 43–58% large-scale) from **Wind** (low SNR, 70% fine-scale) stops U/V noise from corrupting T/RH representations and allows separate regularization/early stopping (U6 showed wind overfits far earlier than T). Unlike `M_v1` (L13, biased mini-batch `sqrt(MSE)` on 1 seed), fixed $w_v = 1/(C_v^2 r_{v,0})$ gives unbiased stochastic gradients.
- **Recipe:**
  - *Inputs:* Same as Lever 1 (or existing `unet.py` as a fast ablation).
  - *Models & Targets:* Two separate specialists (width 48 each): (a) **ThermoNet** predicting `(RH, T)` + auxiliary heads `(q, T_d)` (weight 0.15) with fixed weights `w_RH/w_T = r_T/r_RH ≈ 1.19`, dropout 0.1, 45 ep; (b) **WindNet** predicting `(U, V)` + auxiliary wind speed `|V|` (weight 0.1) + **heteroscedastic log-variance head** `log σ²(x,y)` trained with mixed `0.7·MSE + 0.3·GaussianNLL` to downweight unlearnable chaotic convective cells/days, stronger dropout 0.25, `wd=0.08`, 28–32 ep.
  - *Validation:* 2-seed V1/VM replacing `ens20` partially (`0.30 ens20 + 0.25 specialists + 0.35 zoo8 + 0.10 LGBr + h00`).
- **Expected gain:** **+0.0025 to +0.0050** (stacks cleanly onto Lever 1).
- **Compute:** ~2.0 T4 h (V1/VM) + ~2.5 T4 h (full).
- **Main risk:** Splitting doubles weight storage/inference (manageable at width 48 fp16); verify heteroscedastic NLL doesn't bias the conditional mean on high-wind pixels.

#### 3. Day-Level Spatio-Temporal Neural Emulator (`17×13×24` → `70×35×7`)
- **Mechanism:** WRF is a 24 h cold-start integration forced by the full day's GFS trajectory. Unlike `--runctx` (L18, which repeated day-constant channels across 24 correlated frames/day, inviting memorization) and `ConvLSTM` (L22, 3-step tiny bottleneck), treating **1 UTC day = 1 sample** with temporal self-attention across all 24 h explicitly extracts diurnal temperature range (DTR = cloud/radiation proxy), frontal timing, 6 h Open-Meteo seams, and afternoon convective buildup for 21 UTC V, while keeping low error correlation with single-frame `ens20` and local `zoo8`.
- **Recipe:**
  - *Inputs:* Full-day `X_day` `(24, 17, 13, 4)` + 3 h tendencies + static `70×35` terrain.
  - *Target:* All 7 non-00 scored hours `(7, 70, 35, 4)` residual over `GFS + bias_rec`, plus auxiliary weight `0.25` on the remaining 16 non-00 hours to anchor temporal trajectories.
  - *Model & Training:* Shared compact per-hour encoder on `17×13` (`d=64`) → **2-layer Temporal Transformer** along the 24 h axis with sinusoidal hour positional embeddings → `grid_sample` + shared spatial decoder with 7 hour heads. Regularize heavily for $N \approx 100$ days: **same-season day MixUp** (`Beta(0.4, 0.4)` between days within ±15 days), input noise `σ=0.05`, DropPath 0.2, batch size 4 days, EMA.
  - *Validation:* Day-blocked V1/VM, blended at `0.15–0.25` weight replacing part of `ens20`.
- **Expected gain:** **+0.0020 to +0.0045**.
- **Compute:** ~2.0–3.0 T4 h total (120 days = ~30 steps/epoch).
- **Main risk:** Memorizing ~100 days; requires strict MixUp and low bottleneck width (`d ≤ 64`).

#### 4. Synoptic-Physics & Wind-Exposure GBDTs: CatBoost + Hour-Local `linear_tree` LightGBM
- **Mechanism:** Your only GBDT (`LGBr`, T22b) was a single uniterated prototype with local 3×3 features over non-causal `FBn3_oof`, yet it still beat `C15a` on LB (`0.51103` vs `0.51077`) and both folds want 15% weight on T and U (T39). Trees excel at nonlinear terrain–regime thresholds (e.g., clear-sky nocturnal valley frost; sea-breeze penetration on west-facing slopes) that linear ridges miss. Adding **LightGBM `linear_tree=True`** fits piecewise-linear models in leaves—solving standard GBDTs' inability to extrapolate into July's extreme dry/windy regime (`GFS U = −0.87, RH = 60%`).
- **Recipe:**
  - *Inputs (~45 compact engineered features, no raw 17×13 explosion):* Local 3×3 GFS lags `−1..+1`; **17×13 synoptic contrasts** (west coastal minus east Amazon mean $T, q, U, V$); local/regional divergence, vorticity, $-\mathbf{V}\cdot\nabla T$, $-\mathbf{V}\cdot\nabla q$; **same-day GFS DTR** ($T_{\max}-T_{\min}$), 3 h heating/cooling tendencies; **LCL minus relative elevation** (`125(T−T_d) − HDIFF`, directly flags orographic cloud intersection); **Winstral shelter index `Sx`** along instantaneous GFS wind direction (R19, never built) + flow-dependent slope $\alpha$ (R4); `h mod 6` cycle age; pixel terrain + strictly causal fold-train per-pixel-hour residual mean/std.
  - *Target:* `Y − (GFS + bias_rec)` (clean target, no `FBn3_oof` interpolation leakage).
  - *Models:* (a) **CatBoost** (symmetric oblivious trees, depth 6–7, GPU, `exp(−age/60)` weights), (b) **Hour-block LightGBM** (`03–12 UTC` nocturnal vs `15–21 UTC` daytime) with `linear_tree=True`, `min_data_in_leaf=500`, `linear_lambda=10`.
  - *Validation:* Replace `LGBr` (and test `0.15–0.20` GBDT weight) on V1/VM.
- **Expected gain:** **+0.0020 to +0.0040**.
- **Compute:** ~1.0 T4 h (CatBoost GPU) + ~3 Kaggle CPU h (`linear_tree` LightGBM).
- **Main risk:** `linear_tree` leaves can blow up on out-of-range test rows unless `linear_lambda` is strong and predictions are clipped to physical bounds; verify on both folds.

#### 5. GFS-to-WRF Cross-Attention / U-FNO Neural Operator
- **Mechanism:** Local 3×3 CNNs and fixed stencils cannot represent **flow-dependent upwind advection** or **downwind mountain/gravity-wave propagation** across the Pacific slope (where `r(U)=0.71, r(V)=0.83`). A Perceiver/GraphCast-style Cross-Attention layer lets every WRF location dynamically attend to whichever of the **221 GFS tokens** lie upwind at that hour and wind direction, giving a genuinely distinct global inductive bias to break the 0.90 error-correlation ceiling.
- **Recipe:**
  - *Inputs:* 221 GFS tokens (`17×13`, lags `−2..+2`, coords, GFS-box mean DEM, synoptic gradients) + `35×18` (630) WRF query tokens (pooled terrain, coords, `gfs_to_wrf`, hour embedding).
  - *Model:* 2 self-attention/ConvNeXt blocks on the 221 GFS tokens → 2 multi-head cross-attention blocks (630 queries × 221 keys, 4 heads, `d=64`, with learned 2D relative-position + upwind-alignment bias, attention dropout 0.2) → lightweight 2× upsampling conv decoder to `70×35` with 7 hour heads (optionally replacing one conv block with a low-mode 2D FNO spectral layer, `modes=8×6`).
  - *Target & Training:* Same as Lever 1 (`02..23 UTC`, `exp(−age/60)`).
  - *Validation:* 2 seeds V1/VM blended with `C15c`.
- **Expected gain:** **+0.0015 to +0.0040**.
- **Compute:** ~2.0 T4 h (V1/VM) + ~2.0 T4 h (full); 630×221 attention is tiny.
- **Main risk:** Overfitting unconstrained global attention on ~100 days; enforce strong spatial distance prior (ALiBi/Gaussian bias) and low hidden dimension (`d=64`).

#### 6. Transductive Coarse-Scale Cross-Family Adaptation on `X_test` (+ AdaBN Check)
- **Mechanism:** `X_test` is official data (Rule 7c legal), and July shifts sharply past June (`RH 66.1 → 60.0%`, `U −0.37 → −0.87`). Under extrapolation, **recency linear ridges extrapolate linearly** (far lower VM period-mean error than U-Nets: `0.19/0.28` vs `0.27/0.37`), while CNNs drift. L14/L28 pseudo-labeling failed only because it distilled **U-Nets into U-Nets**. Instead, anchor ONLY the **coarse (≥30 km low-pass) component** of the neural network's output on unlabeled `X_target` to the recency linear ensemble (`GLtau30 + HLd_tau30` / `zoo`), transferring linear dry-season extrapolation into the CNN without erasing its fine-scale terrain skill. Separately, **verify if `unet.py` uses BatchNorm2d**; if yes, **AdaBN** (recomputing BN stats on `X_recent + X_test`) is a zero-retrain shift fix.
- **Recipe:**
  - *Coarse transductive fine-tuning:* Start from trained U-Net/Lever-1 checkpoints; fine-tune 6–8 epochs at low LR (`1e-4`) on `L_sup(X_train, Y_train) + λ_c · ||LP30(f_θ(X_target)) − LP30(f_lin(X_target))||²`, where `LP30` is a 10×7 average pool (~30 km blocks) and `f_lin` is fit strictly on fold-train labels (`Y_Feb..May` for V1; `Y_Feb..Apr` for VM; full train for test). Test `λ_c ∈ {0.1, 0.3}` and apply per-variable (test `T, U, V` separately from `RH`, since U-Net beat zoo on V1 RH mean!).
  - *Validation:* Strictly leak-free—`Y_June` (V1) and `Y_May` (VM) are never touched; only `X_June` / `X_May` enter the unsupervised term.
- **Expected gain:** **+0.0015 to +0.0035** (larger if July's extreme U shift causes VM-like CNN mean drift).
- **Compute:** AdaBN <5 min; fine-tuning 5–10 members ~0.5–1.0 T4 h.
- **Main risk:** If `f_lin` drifts worse than the CNN on a variable (as on V1 RH), anchoring hurts that variable; gate strictly per variable on both folds.

#### 7. Pretrained TabPFN v2 / v2.5 Residual Ensemble on Terrain-Clustered Hour Tables (Rule 7a)
- **Mechanism:** Rule 7a explicitly permits public AI models (L54 E2), and T7 was never executed. Nonlinear ridges overfit because each pixel×hour has only ~100 effective days. **TabPFN v2/v2.5** performs zero-gradient Bayesian in-context nonlinear regression built specifically for tables of $N \in [100, 10000], D \le 50$, bringing a genuinely distinct 4th model family (transformer prior) with low error correlation to CNNs, ridges, and trees.
- **Recipe:**
  - *Inputs:* ~30 compact features from Lever 4 (local 3×3 GFS lag 0 + tendencies + 17×13 synoptic contrasts + DTR + LCL + `Sx` + pixel DEM/slope/aspect/TPI/coords).
  - *Target:* **Residual over a causal recency linear ridge (`Y − P_GLtau30_causal`)** so TabPFN only models bounded nonlinear residuals while preserving linear July extrapolation!
  - *Grouping & Inference:* Partition the 2,450 WRF pixels into ~40 spatial/GFS-cell groups (~60 pixels each). For each `(scored hour h ≠ 00, variable v, group g)`, construct an in-context table of the most recent ~80–100 training days × ~60 pixels (`N ≈ 4,800–6,000` rows—TabPFN's sweet spot) and predict all validation/test rows of group `g` in one forward pass. Prioritize **RH and T** first (where T39 showed nonlinear features pay), then test U/V.
  - *Validation:* Strictly causal V1/VM; blend at `0.10–0.15` weight with `C15c`.
- **Expected gain:** **+0.0015 to +0.0035**.
- **Compute:** ~1.5–2.5 T4 h total (pure inference, no training).
- **Main risk:** Inference latency in the reproducible Kaggle notebook (must cache weights in `bh-weights` and stay within session limits) and variance on U/V if not anchored to a linear base.

#### 8. Cold-Start-Clean Non-Circular `zoo` Fix + Full-Grid (`17×13`) Supervised Reduced-Rank Regression (RRR)
- **Mechanism:** Two zero-GPU statistical-downscaling fixes: (a) **Fix the circular hour-distance bug in `zoo8`** (see §3 below), where `sig = 2 h` pulls `00/01 UTC` cold-start frames into `21 UTC` (~10% weight) and `03 UTC` (~22% cross-run weight); (b) **Replace T30's unsupervised PCA with supervised Reduced-Rank Regression (RRR / PLS)** from the full `17×13` GFS field (+ synoptic physics) to all `2,450×4` pixels jointly per scored hour. T30 failed because PCA maximizes input variance rather than input→WRF cross-covariance; RRR extracts the exact low-rank synoptic→3 km modes via one SVD without overfitting ~100 days.
- **Recipe:**
  - *Non-circular `zoo`:* In `zoo.py` / `zoo37.py`, restrict training rows for non-00 scored hours (`03..21`) strictly to `hour ∈ [02..23]` using non-circular distance `|hour − h|`.
  - *Hour-local RRR member:* Per scored hour `h ∈ {03..21}` (non-circular `sig = 1.5 h`, `tau = 45 d`), map standardized full `17×13` GFS (`lags −1, 0, +1`, `663` features) + daily DTR to `Y − GFS` (`9,800` targets) via ridge-regularized RRR: solve ridge $\hat{B}_\lambda = (X^T W X + \lambda I)^{-1} X^T W Y$ with strong $\lambda$, then take the top $r \in \{15, 25, 40\}$ singular vectors of $W^{1/2} X \hat{B}_\lambda$ (choosing $r, \lambda$ via causal expanding-window inner split, never V1/VM).
  - *Validation:* Evaluate clean `zoo` + RRR member vs `C15c` on V1/VM.
- **Expected gain:** **+0.0015 to +0.0030** (highest ROI per minute of compute).
- **Compute:** ~20–30 min CPU.
- **Main risk:** Choosing $r$ too large reverts to overfit full-grid ridge; validate strictly on both folds.

> **Why Generative/Diffusion Downscaling (CorrDiff / Flow Matching) Is Not in the Top 8:** Under RMSE, the Bayes-optimal predictor is strictly $\mathbb{E}[Y \mid X]$. Single generative samples double irreducible error variance; averaging $M$ samples merely approximates $\mathbb{E}[Y \mid X]$ at $M\times$ inference cost while needing orders of magnitude more than ~120 days to fit a 9,800-D conditional density. The probabilistic technique that *does* help RMSE at $N = 120$ is **heteroscedastic NLL / uncertainty-weighted regression** (included in Lever 2).

---

### 3. Mistakes and Premature Conclusions in Your Log

1. **Bug in `zoo8` (T28 §2, T37): Circular hour-distance leaks the 00 UTC cold-start into `21 UTC` and `03 UTC`.**
   T28 specifies `exp(−0.5·(dh/sig)²)` with **circular** `dh` and `sig = 2 h` (5 of 7 hour-local members in `zoo8`, 4 of 5 in `zoo5`). Because WRF cold-starts at 00 UTC (`r(U,V) = 0.06/0.07` vs `0.62–0.88` later), `h = 21 UTC` (**your worst cell: 19–23% of V MSE**) puts **~10% of its sample weight** on `00–01 UTC` of the *next* run (`0.325` at 00 UTC, `0.135` at 01 UTC), and `h = 03 UTC` puts **~22% of its weight** on `01/00/23/22 UTC` across the cold-start boundary (plus 17.6% on 02 UTC spin-up). Your `ens20` U-Nets have the same flaw: they train on 00 UTC even though `h00` overrides it.

2. **Confounding the `17×13` GFS encoder with the broken climatology target (T13 / L38).**
   `fam_a.py` was the only model to encode the full `17×13` GFS grid (keeping the 82% margin that forces WRF's lateral boundaries), but it used the starter climatology target—which U2 (`0.3875` vs U1 `0.4556`) had already proven loses **−0.068**. Dropping `fam_a.py` prematurely discarded the `17×13` encoder instead of testing it on the `GFS + bias` residual target.

3. **Declaring the U-Net family finished at L16 and never porting post-L16 discoveries back to it.**
   T14 only tested a 16-dim global FiLM while still training on 00 UTC (so FiLM spent its capacity on 00 UTC `0.171 → 0.142` and didn't separate diurnal dynamics). Recency weighting was rejected globally from a noisy 30-day step-function bias on an early 0.42 LightGBM (Experiments table) and exploding `p/(1−p)` classifier weights (`SH5_v1`, L13)—**smooth `exp(−age/τ)` recency was never tested on the U-Net**, even though `GLtau30` and `HLd_tau30` are two of your strongest `zoo` members.

4. **Single-seed rejections of real levers (L13).**
   `M_v1` (metric loss, `0.4559`), `ROT_v1` (`0.4508`), and `SW2_v1` (`0.4634`) were each evaluated on **1 seed on V1 only** against a baseline with `±0.004` seed noise (`0.4633` / `0.4579`). `SW2_v1` actually beat the baseline mean (`0.4606`) and was still dismissed as "neutral."

5. **Non-causal 5-block OOF caused T31 (`−0.0361 V1`) and T38 (`−0.0037 V1`) to fail by design.**
   Building OOF predictions with bidirectional contiguous blocks forces interior blocks (1–3) to **interpolate** across the seasonal transition while the held-out month **extrapolates forward** (T38 itself noted block 4 collapsed to `0.380`, and U-Net OOF scored `0.49` vs `0.46/0.40` held out). That miscalibrated residual targets (T31) and stacker weights (T38). Any second-stage training under seasonal drift must use **strictly causal expanding-window OOF** (predicting May from Feb–Apr, June from Feb–May).

6. **Conflating shared input blindness with an irreducible noise floor (T39).**
   `ens20` and `zoo8` correlate `0.89–0.92` partly because **both are blind to the same 82% GFS margin, full-day trajectories, and synoptic/thermodynamic physics**. Concluding from their shared error that 0.52 requires cheating underestimates what a genuinely upgraded neural + physics-GBDT + TabPFN stack can recover—especially in T and RH, where 43–58% of error is ≥30 km and metric leverage is 1.7×–2.0× higher.

7. **Fold-peeking in `C17b` (T39) and asymmetric VM ensembles (L28–L76).**
   `C17b`'s `zoo5` pruning and per-variable weights were selected after inspecting both V1 and VM surfaces (risking selection bias across only 2 folds, and dropping 3 ridge members reduces variance protection on July), while VM's 6-member U-Net ensemble (vs 15 on V1) has quietly complicated every cross-fold comparison since L28.

**Execution priority given your Dec 2 model freeze:** Run **Lever 8** first (30 min CPU, instant clean baseline), launch **Lever 1 + Lever 2** together on Colab/Kaggle T4 (highest single-bet ceiling—rebuild the neural half!), run **Lever 4** on Kaggle CPU/GPU in parallel, and test **Lever 6** (AdaBN + coarse transductive anchor) on the winners. Keep perspective on the rubric too: `+0.010` private LB is ~0.7/100 rubric points versus 45/100 for Nina Alerta, so cap the model sprint cleanly at Dec 2.
