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
- S7: "todo el objetivo es llegar a 52 ahorita y para diciembre el 7" (public LB ≥ 0.52 now; deliverables finished by Dec 7).
- S8: "si pues a las 7 que se habilitan los demas usos hay que administrar esos 10 usos" (10 Kaggle submissions per UTC day, reset 00:00 UTC = 19:00 Peru; spend them deliberately).
- S10: "dale ambos en paralelo dale" (answer to: freeze C1 and build the deliverables, or keep hunting 0.52 → both in parallel: deliverables now, one bigger model bet on Kaggle alongside).
- S11: "ñvuelvena empezar u noaso atrás para dar dos adelante lee todo hasta debajo de las piedras una investigación completa de. como podemos llegar hacernesto dale completo" (step back: re-read everything, a complete investigation of how to reach the goal, read-only until a plan is chosen).
- S12 (user's choice): "Plan completo + entregables (recomendado)" = today the last slot on C1 smoothed (PCA projection); today and tomorrow a second model family + hour conditioning + bias fix, each validated on May and June, then 2–3 submissions; reporte and app in parallel.
- S13 (user's choices): weights published as a "Dataset privado de Kaggle"; product user "Ambos con la misma app" (producers and municipality / civil defense, one app with two views and per-hazard alerts); format "Web + bot" (responsive web with the 3 km map of the next 24–72 h from current Open-Meteo GFS, plus a WhatsApp/Telegram bot with daily alerts).
- S14: "esta bien le falta personalidad investiga culturas peruanas Chimu mochica etc e inkas rlbjetivo es ofrecer un producto con personalidad primero haz una investigación después pásame imágenes con propuestas y ya después las que me gustan haces el canvas y ahí decidimos me entiendes dale" (order: cultural research → image proposals → canvas only of the liked ones → decide).
- S9: "ya pues mejora y gastemos esas 2 despues sigamos mejorando tratando de subir con esas ultimas 2 dal" (of the 4 slots left until 2026-11-28 00:00 UTC: improve, submit 2, keep improving, submit the last 2).

## Tasks

| ID | Specs | Task | Route | Commit |
|---|---|---|---|---|
| T1 | S4 | Validation harness with the official metric, temporal splits V1 (June) and V2 (Jun 16–30) | inline | |
| T2 | S1,S3 | Baselines: climatology, GFS interpolated, GFS + mean bias, per-pixel ridge (MOS) | inline | |
| T3 | S2,S3 | Deep research: papers and repos for WRF emulation and downscaling | explore | |
| T4 | S1 | Residual U-Net trained on Colab T4, with ablations | inline + Colab | |
| T5 | S1 | Ensemble and blend, then a Kaggle submission | inline | |
| T6 | S5,S10 | `train/submission_notebook.ipynb` that reproduces C1 (ens20 + 00 UTC wind fix): train mode (fixed seeds, relative paths, official data only) and predict-only mode from fp16 weights in `models/`; verified against C1.csv | worker + Kaggle | 19d9f4c (L32) |
| T7 | S1,S6 | Tabular track on a second Colab machine: LightGBM (from scratch) and TabPFN-2.5 (pretrained) residual models with the same output format as unet.py | worker | |
| T8 | S7,S8,S9 | Batch 1: measure on V1 and VM (a) pseudo-label members added to the ens20 ensemble, (b) per-pixel linear wind fix at 00 UTC, (c) 2 full-data ConvLSTM members; build the 2 best candidate CSVs; the parent submits | worker + Kaggle | done (see L28) |
| T10 | S7,S10 | Model bet in parallel with T6: 1–2 research-backed hypotheses (e.g., EMA/SWA weight averaging with a longer cosine schedule, wider U-Net, whole-day GFS context) tested as 2-seed V1 and VM twins on Kaggle; bar ≥ +0.003 on both folds; if it passes, full-data members and a candidate; the parent submits | worker + Kaggle | f0c510e, no gain (L33) |
| T11 | S7,S11 | Full research reset, read-only, 4 parallel lines: R1 rules, data, evaluation, starter notebook and public signals; R2 audit of every experiment and assumption; R3 worldwide state of the art for GFS→WRF emulation and wind; R4 data forensics (time alignment, GFS cycles, ids and public split, unused fields, persistence). Synthesis → ranked plan with evidence | explore ×3 + verify | done, no code (L35) |
| T12 | S7,S12 | C10 = C1 + PCA projection of the outputs onto the top-k training WRF patterns; re-validate k on V1 and VM (R4: k=100 +0.0022/+0.0015) on top of the 00 UTC fix; build the CSV; the parent submits before 2026-11-28 00:00 UTC | worker | done (L37) |
| T13 | S7,S12 | Second model family for the blend: starter-style network (anomaly vs hour-of-day climatology target, GFS encoder + grid_sample) improved with our training learnings, plus a joint multivariate per-pixel ridge member; 2-seed V1/VM; blend with the U-Net ensemble; bar ≥ +0.003 on both folds | worker + Kaggle | 6d77860 (L38) |
| T14 | S7,S12 | unet.py opt-in: hour embedding or per-hour heads, forward GFS lags up to +7 h, cross-fitted (date-blocked) bias; 2-seed V1/VM on Colab; bar ≥ +0.003 on both folds | worker + Colab | dac23ae, no gain (L39) |
| T15 | S5,S13 | Publish the 20 fp16 members + manifest + norm stats as a private Kaggle dataset and make the notebook's predict-only mode run on Kaggle from it | worker + Kaggle | 3203265 (L40) |
| T16 | S13 | Product: responsive web app (two views: producer, authority; per-hazard alerts from the ensemble on current Open-Meteo GFS, 24–72 h) + WhatsApp/Telegram bot; design first with gentle-design | design + worker | |
| T18 | S14 | Cultural research for the product's personality: Chavín, Recuay, Moche, Chimú, Inca (and others relevant to Áncash), visual languages, palettes, Quechua naming, respectful-use rules | explore | docs/IDENTIDAD.md (L44) |
| T19 | S14 | Image proposals (Google Flow, Nano Banana Pro) per cultural direction; the user picks | inline + Flow | 6 images (L44) |
| T20 | S13,S14 | Canvas artboards only for the liked directions; decide with the user | inline (gentle-design) | |
| T17 | S5,S13 | REPORTE_PRODUCTO.md and the video pitch script | inline | |
| T9 | S7,S9 | Batch 2: diagnose where the V1/VM ensemble error lives (bias vs variance per hour/pixel/variable, drift by date, train/test periods), find a lever worth ≥ +0.003 on both folds, train it on Kaggle/Colab, build the last 2 candidates before 2026-11-28 00:00 UTC; the parent submits | worker + Kaggle/Colab | diagnosis done, no lever found (L29, L30) |

## Log

- L1 (user, 2026-11-25): "dale vamos interar hasta obtener el mejor resultado investiga como hacer lo mejor posible investiga papers o investigaciones que hagan algo similar etc para mejora el modelo dale completo dime cual es el plan de donde sacaste para poder mejorar y llegar al 0.999999"
- L2: A score of 0.999999 is not achievable. It would require predicting WRF exactly, and GFS at 27 km lacks the sub-grid information. Explained this to the user and set the target to the best possible leaderboard score.
- L3: The local baselines run was OOM-killed (the laptop has 7.5 GB RAM) and took down the user's terminals. Decision: all heavy compute runs on Colab T4 only. Baselines on V1 (June): climatology 0.078, GFS interpolated -0.128, GFS + bias(hour,cell) 0.304, per-pixel ridge MOS 0.334.
- L4 (user): "primero investiga como sacar el mejor puntaje mulpiples metodos y vamos probando todos una linea de investigacion y otra de pruebas y otra de investigacion de las pruebas ya lguien convergiendo todo te parece"
- L5 (user): "vamos con los dos pre y de cero dale hazme feliz podemos tener dos maquinas tranqui". Decision: machine 1 (Colab session `bh`) runs the from-scratch U-Net; machine 2 (Colab session `bh2`) runs the tabular track (LightGBM + TabPFN). Pretrained-weight submissions stay separate until the organizers confirm they are allowed.
- L6 (user): "bueno hay de 0,507 asi que toca ponernos las pilas". Leaderboard 2026-11-26 ~04:30 UTC: top 0.51599 (SciTeX), then 0.508, 0.506; 9 teams between 0.49 and 0.52 (likely a shared recipe). Target: > 0.52, then 0.55+.
- L7: The Colab CLI hung on the md5-check exec and no data reached the VM; free Colab refuses a second GPU session. Decision: both tracks run as private Kaggle GPU kernels (data already mounted): `bh-sweep1` (U-Net) and `bh-tabular1` (LightGBM + TabPFN), via `train/exp/kaggle_run.sh`.
- L8 (user): "bien sabes nc si vale la pena un mandar un subagente de asesor para que nos diga si estamos bien o mal". Devil's-advocate review findings:
  - [BUG, fixed] `--pseudo-weight` was overwritten by the shift weights in V1/V2 (introduced after sweep 5 was launched, so sweep 5 results are valid).
  - [RISK, resolved] pseudoV1_val.npy is the EQUAL-weight mean of 8 V1-trained models (no NNLS on June). Now reproducible via `train/exp/make_pseudo.py`, which asserts split=V1. The P_v1 gain (+0.006) is near seed noise (±0.004): confirm with more seeds.
  - [RISK] BL1/BL2 V1 scores are optimistic: NNLS weights are fitted on June itself.
  - [RISK] Deliverables missing: submission_notebook.ipynb, weights in models/, REPORTE_PRODUCTO.md, app. The final LB pick must be reproducible by one notebook within a Kaggle/Colab session.
  - [RISK] Product: the U-Net uses GFS t+1, t+2 (lags −2..2). It needs its own windowing at the forecast edge, and must save corr/mu/sd/static arrays with the weights. 7×w64 fp32 ≈ 230 MB, so use fp16 or Hugging Face.
  - [IDEA] Metric-aligned loss (mean_v sqrt(MSE_v)) + upweight scored hours: implemented (`--metricloss`, `--scoredw`).
  - [IDEA] Shrink the wind residual toward the base (α_U, α_V); needs LB probes.
  - [PRIORITY] Freeze the model around Dec 2. Then notebook + weights (2 days), then product/report/video (5–6 days).
- L9: Sweep 5 (V1): P_v1 (pseudo-labels, w=1) 0.4691; P05_v1 (w=0.5) 0.4692; the best non-pseudo single model W64_lr1e3 scores 0.4633.

- L10 (user): "investiga bien en tdoo el mundo como se hace esto que estamos haciendo para ver si hacemos algo mal". Worldwide audit (Fable 5.2): most steps OK (bilinear interpolation, residual target, MSE, forward-chain validation, no leakage). Fixes: thermodynamic RH/T base (MicroMet/MeteoIO), HDIFF = DEM − GFS-box-mean DEM (MeteoSwiss), Doury two-step input standardization (Météo-France), ablate the learned per-pixel embedding, shrink the wind residual. Implemented as `--thermo`, `--hdiff`, `--doury`, `--nolearned` and tested in sweep 7 on VM and V1.
- L11: DEM orientation verified: corr(mean WRF T, dem) = −0.934; with flipud(dem) it is −0.038.
- L12: Sweep 6: **pseudo-labels confirmed** (P_v1 0.4691, P05_v1 0.4692, P_s1 0.4683 vs no-pseudo 0.4633/0.4579; +0.008). **MOS base rejected**: MOS_v1 0.4430 vs ~0.46 for bias; MOS_vm 0.4100.

- L13: Sweep 6 Kaggle part (V1; baseline W64_lr1e3 seeds 0.4633 / 0.4579): M_v1 metric loss 0.4559 (no gain), SH5_v1 covariate-shift weights 0.4415 (worse), ROT_v1 wind frame 0.4508 (worse), MOSM_v1 0.4450 (worse), SW2_v1 scored hours ×2 0.4634 (neutral). VM fold baseline B_vm 0.4129. Only the pseudo-labels survive.

- L14: Pseudo-labels act as **distillation**. Single students score 0.468–0.469 (P_s2 0.4693), close to the 8-model teacher mean (0.4722), but the mean of 4 students (0.4704) does NOT beat the teacher. 50/50 students + teacher scores 0.4718. Decision: for the LB, grow a diverse full-data ensemble. Pseudo-label students are valuable for the **product**: one weight file of near-ensemble quality. pseudo_test.npy = equal mean of F64_s0..4 + B_lag5_bias_full (make_pseudo.py).

- L15: Sweep 7 (VM / V1; baselines 0.4129 / ~0.4606): thermo 0.4125/0.4621, hdiff 0.4142/0.4625, doury 0.4087/0.4619, nolearned 0.4115/0.4634, all three 0.4137/0.4598. None beats seed noise alone. **But they add ensemble diversity**: V1 ensemble of 4 → 0.4694, 8 → 0.4722, 12 → 0.4742, 16 → 0.4740 (plateau); 8 diverse-only → 0.4734 vs 8 base → 0.4722. Decision: final = equal-weight ensemble of ~12–16 diverse full-data U-Nets. Training full versions now (fulldiv.txt on Kaggle, full8.txt on Colab).

- L16: The full-data ensemble is complete: 20 U-Nets (F64_s0..4, B_lag5_bias_full, F64lr_s0/s1, F48_e7_s0, F48_d2_s0, F48_s0/s1, FTH_s0/s1, FHD_s0, FDO_s0, FNL_s0, FALL_s0, FSW2_s0, FM_s0), about 6–8 min each on a T4. Distilled students for the product: DST_s0/s1 (full + pseudo_test from the private Kaggle dataset bh-pseudo; 33 MB fp32 each). Submission ens20 (equal weights, no LB-tuned constants) + 3 per-variable probes scheduled for 00:01 UTC Nov 27.

- L17 (user): "pon a investigar agentes eso que nadie puede encontrar". **Data forensics finding: WRF restarts daily at 00 UTC.** Mean |Y_t − Y_{t−1}| jumps into 00 and 01 UTC (RH 12.1 / 8.4 vs 3–5 elsewhere; T 2.21 / 2.27 K vs 0.4–1.5 K) while GFS is continuous (T 0.80 / 0.39 K). Our V1 ensemble error grows with lead time since 00 UTC: normalized RMSE 0.153 at 00 UTC, 0.37 at 01, 0.51 at 03, ~0.60 at 08–12, V up to 0.89 at 21–23. Implemented `--runctx` (GFS at the 00 UTC init of the same day, mean GFS since init, lead time) and sweep runctx.txt on Kaggle. Temporal smoothing of outputs rejected (0.4742 → 0.4718 at w = 0.1). ConvLSTM sweep (clstm.txt) running.

- L18: Run-context features rejected: RC_vm 0.4100 / 0.4157 (base 0.4129), RC_v1 0.4615 / 0.4589 (base ~0.4606). Interpretation: the post-init divergence of WRF from GFS is the chaotic, non-learnable part, which is the likely shared ceiling.
- L19: C-constant estimator (C² ≈ |P−S|² + RMSE² under calibration): on V1 it estimates RMSE within 3–7% (slightly optimistic, mostly wind). Test estimate for ens20: r = RH 0.295, T 0.455, U 0.658, V 0.745; full-test score ≈ 0.462 (optimistic). Wind is the bottleneck.
- L20: Reference thesis downloaded via Playwright (docs/refs/, git-ignored; ScienceDirect blocks headless browsers with Cloudflare 1000). WRF D1 15 km / D2 3 km, default physics, 11 months, GFS as initial and boundary conditions; GFS 17×13 with ~1.1° margin; their WRF grid was 36×18 (the competition data was regridded to 70×35); ConvLSTM with a 3-step sliding window, horizons t, t+1, t+2. Full read delegated.

- L21: The thesis confirms daily 24 h cold starts at 00 UTC (`run_hours=24`, `start_hour=00`, `restart=.false.`), Nov 8 2023–Aug 6 2024, hourly GFS boundary forcing, default 'tropical' physics. The thesis's best ConvLSTM ≈ 0.43 in our metric (we are at ~0.47). At 00 UTC, a per-pixel linear map beats the U-Net for wind (r U 0.100 / V 0.092 vs 0.128 / 0.125), but 00 UTC is only 1/8 of scored hours (~+0.002); kept as a final tweak.
- L22: ConvLSTM (clstm 32) results: CL_v1 0.4623, CL_vm 0.4151 (≈ +0.002 on both folds, within noise; possible ensemble member); long sequence CLL_v1 0.4512, CLL_vm 0.4113 (worse).
- L23 [BUG fixed]: /tmp is a RAM-backed tmpfs (3.7 GB). Kaggle/Colab download dirs from mktemp were never deleted, so /tmp filled up ("Disk quota exceeded") and took RAM from the laptop. Cleaned only this session's files (kept the ens20 submission files). kaggle_run.sh, kaggle_wait.sh and colab_bg.sh now delete their temp dirs/tarballs on exit. Only A_lag3_bias.json was corrupted and was removed; the ens20 members were verified intact.
- L24: Submissions of 2026-11-27 (UTC day; mafi was suspended, so they went out at 03:39 UTC instead of 00:01): sub_ens20 **0.49643** (best; #16/34), probes RH 0.23133, T 0.23626, U 0.16620 (Σ gain vs climatology RH −0.54, T −0.56, U −0.28, V −0.22, total −1.60; leader total ≈ −1.69), wind shrink α=0.8 0.49393, α=0.6 0.48257 (fit optimum α≈0.96, no gain; shrink rejected). 6 of 10 slots used; 4 left until 2026-11-28 00:00 UTC. Leaderboard top: SciTeX 0.51938, wslm 0.51464, NoTeX 0.50912.
- L25: Work moved from mafi to rodrigo's PC: `~/become-human-hackathon-ia-pucp` (rsync of the whole tree without .venv; new .venv with Python 3.14 and the mafi freeze, torch 2.15.0+cpu; Kaggle token at ~/.kaggle/access_token; Colab CLI authenticated with oauth2). The mafi session is idle with no jobs and must not be used for submissions. Commit 150127a carries the mafi session's uncommitted work. The old `~/hackathon-ia-pucp` has a corrupted git object and is not used.
- L26 (user, 2026-11-26 Peru): "ya trae todo lo que se estaba haciendo ahi aqui y para continuar desde aqui todo el objetivo es llegar a 52 ahorita y para diciembre el 7" → S7. Also: "obvio seguimos corriendo en kaggle y colab no seas pendeibis" (compute stays on Kaggle/Colab; this PC only orchestrates).
- L27 (user): "si pues a las 7 que se habilitan los demas usos hay que administrar esos 10 usos" → S8. Then: "ya pues mejora y gastemos esas 2 despues sigamos mejorando tratando de subir con esas ultimas 2 dal" → S9, T8, T9. Decision: the parent alone submits; workers prepare CSVs with local V1/VM scores. Rationale for 0.52: the leaderboard shows 0.519 is reachable (SciTeX on day 1), so the "structural ceiling" in L18 is not accepted as final; the only proven single-model lever not yet in the ensemble is pseudo-label training (+0.008, L-sweep notes).
- L28 (T8): Validation vs plain ensembles (V1 15 members 0.47416, VM 6 members 0.41669): pseudo-label members P_v1/P_s1/P_s2 lower V1 (−0.0002 to −0.0003; no VM twin) → dropped; 00 UTC per-pixel linear U/V fix blended 50/50 +0.0003/+0.0002; ConvLSTM member +0.0002/+0.0005; both +0.0005/+0.0007. New full ConvLSTM members FCL_s0/s1 (Kaggle bh-clstmfull, ~14.5 min each). Submitted 2026-11-27 ~05:00 UTC: **C1** (ens20 + 00 UTC fix) **0.49650** (new best, +0.00007, noise), **C2** (C1 + FCL_s0/s1) 0.49622. 2 slots left until 2026-11-28 00:00 UTC. Conclusion: small tweaks are exhausted; 0.52 needs a lever an order of magnitude bigger.
- L29 (T9 diagnosis, t9_diag.py → out/t9/t9_diag.json): train 2024-02-18..06-30 (11 days missing), test 2024-07-02..08-04 (33 days, starts 1 day after training, like V1/VM). Test is drier and windier than June (domain GFS RH 73.5 May / 66.1 Jun / 60.0 test; U −0.30/−0.37/−0.87). Oracle gains: fold mean bias 0.0009 (V1) / 0.0056 (VM); pixel×hour bias that survives a half-days split 0.017 / 0.088; per-day per-pixel offset 0.086 / 0.075; 56–87% is the rest. End-of-training bias does not predict fold bias (corr −0.49..+0.05). Worst pixels: steep, Pacific-facing west half, not the highest. Every cheap recalibration (last-k bias, trend, May-bias transfer, a+bP) loses on V1. Huge month effect: VM-trained twins score 0.311 on June vs 0.474 for V1-trained twins. Update extrapolation P_V1 + λ(P_V1 − P_VM) (t9_infer.py validated to float16 against saved val preds; t9_extrap.py): best = domain-mean wind only, λ 0.75, +0.0005 → below the +0.003 bar; no C3/C4 built.
- L30 (T9c, t9_slow_a.py): H1 "slow GFS running means (k = 3, 7, 15 days) explain the month shift" rejected: they lose to the last-30-day mean on V1 for every variable; a same-day GFS control does better, i.e., the shift is explained by the current GFS state the U-Net already sees. Probe C7 = C1 + domain-mean wind drift (U +0.098, V +0.083; t9_build_c7.py) scored **0.49550** (−0.0010 vs C1): the June→July wind drift does not continue, the ensemble's mean wind is already right. Status 2026-11-27 ~06:20 UTC: best C1 0.49650, #18; leader SciTeX 0.51938. 1 slot left until 2026-11-28 00:00 UTC. No validated lever reaches +0.003.
- L31 (user): "dale ambos en paralelo dale" → S10. Decision: C1 is the frozen reference submission; T6 (notebook + weights) and T10 (model bet) run as two parallel workers with disjoint surfaces; T6 does not edit train/exp/, T10 adds only opt-in flags to unet.py. Weights stay out of git until the user decides where to publish them (Hugging Face or a Kaggle dataset).
- L32 (T6, 19d9f4c): `train/submission_notebook.ipynb` (generated by train/nb/make_notebook.py; MODE predict|train, SMOKE; env overrides BH_MODE/BH_SMOKE/BH_OUT) reuses unet.py's setup and `predict`, t8_eval's wind fix and common.write_submission. models/: 20 fp16 members (280 MB, git-ignored), manifest.json (args, seeds, sha256), windfix00.npy, norm_stats.npz (git-ignored by *.npz; recomputed and checked). Predict-only on CPU: 27m55s, matches C1.csv (max |Δ| RH 0.016, T 0.026, U 0.004, V 0.003 = one float16 step of one member; RMS/C ≤ 8e-4). Train smoke (1 member, 1 epoch): OK. Kaggle private kernel rodrigopiantoanton/bh-t6-notebook v1, train mode on 2× T4: 20/20 members in ~68 min; submission passes checks; differs from C1 by GPU non-determinism (mean |Δ| RH 0.30, T 0.035, U 0.051, V 0.047; same means). Predict-only on Kaggle needs the weights published as a dataset (user decision).
- L33 (T10, f0c510e): opt-in --swa/--swa-lr/--ema-extra/--light in unet.py, default unchanged (t10_check.py: identical tensors, first-batch loss, 1-epoch outputs). 2-seed results vs matched W64 baseline (V1 0.4606, VM 0.4149): W96 +0.0026 / +0.0002; SWA −0.0253 / −0.0137; EMA 0.998 −0.0214 / 0.0000; EMA 0.9995 −0.037 / −0.040; averaging three EMA readouts +0.0010 / +0.0014. EMA 0.999 is a sharp optimum (acts like stopping at epoch 30–35). Kaggle bh-t10a + bh-t10b ≈ 0.85 GPU-session hours. No candidate built. Whole-day context not tested (runctx already covered the information available causally).
- L34 (user, 2026-11-27 morning): "ñvuelvena empezar u noaso atrás para dar dos adelante lee todo hasta debajo de las piedras una investigación completa de. como podemos llegar hacernesto dale completo" → S11, T11. Starter notebook pulled to /tmp/pucp-research/starter/ for R1.
- L35 (T11 synthesis). R1 (Kaggle pages via r.jina.ai mirror): metric = joint RMSE per variable over all scored pixels×hours (00,03,…,21 UTC), matches common.score; **public LB = ~30% of test days (~10 days), private = ~70%, split by whole days**; public is easier (clim 0.0965); top-team gaps of 0.01–0.02 may be day-sampling noise; final = 2 chosen submissions, private decides. GFS comes from Open-Meteo historical-forecast (stitched first hours of each 6-hourly run). Only official data allowed; pretrained weights not addressed; no public trace of top teams. Quick single-entry scores (404 Sleep 0.50448 in 1 entry, PASSWORD 0.50419 in 5) show a common recipe reaches ~0.50 fast. R2: no metric mismatch; ratio to subset climatology explains all local↔LB numbers (ens20 local 0.570 vs LB 0.557); reaching 0.52 needs −4.7% relative RMSE (~+0.025 V1-equivalent); the bias channel is in-sample (training residuals have zero per-hour×pixel mean); never tried: hour embedding / per-hour heads, cross-fitted bias, per-pixel residual-std normalization, stacked per-pixel linear at all scored hours, starter-style target (anomaly vs hour climatology) as a different model family. R3: no published lever closes 0.023 against a strong ensemble; best ideas: joint multivariate per-pixel linear member (Knyazhitskiy 2026), diverse architectures in the blend (LEAP ClimSim), season-distance weighting (CASPER); upper-air inputs not available (X has 4 surface vars only). R4: no unused fields; alignment correct (RH +1 h; night RH/T match GFS ~13/05 UTC → forward context up to +7 h worth ~+0.001–0.002); GFS natively hourly, tiny 06/18 UTC seams; **36×18 hidden-grid hypothesis refuted** (full-resolution target); PCA projection of ensemble outputs onto the top k training PCs: k=100 +0.0022 V1 / +0.0015 VM, k=50 +0.0009/+0.0020 (no training); daily error persistence real (lag-1 0.38–0.60) but needs yesterday's WRF, unavailable. Honest odds of +0.01 from known levers < 30%; stacking small levers ≈ +0.005–0.008.
- L36 (user): chose "Plan completo + entregables (recomendado)" → S12; then weights "Dataset privado de Kaggle", user "Ambos con la misma app", format "Web + bot" → S13. Tasks T12–T17 added. Order: T12 first (slot expires 19:00 Peru), then T13, T14, T15 in parallel (disjoint surfaces: train/exp/fam2/**; train/exp/unet.py + t14 files; train/nb/** + models/**), then T16 design with the user and T17.
- L37 (T12, t12_pca.py): PCA on raw training WRF fields, per-pixel centre, all 4 variables; on the C1 analog k=75 gives +0.00193 V1 / +0.00180 VM (rule: largest minimum gain over both folds; k=100 +0.00212/+0.00147; per-hour centring and residual space worse). C10 = C1 + k=75 projection (PCA on all 2935 training hours), sha256 5d9b9b02…; mean |C10−C1| RH 1.20, T 0.14, U 0.28, V 0.25. Submitted 2026-11-27 15:20 UTC: **C10 0.49673** (new best, +0.00023 vs C1). Daily quota of 2026-11-27 UTC now used up (10/10).
- L38 (T13, 6d77860): family A (starter-style net, train/exp/fam2/fam_a.py) alone V1 0.373–0.392 / VM 0.343–0.375, weak; family B (joint per-pixel ridge, fam_b.py) FBn3 (3×3 GFS neighbourhood at lags −1..+1) V1 0.406 / VM 0.393. Blend ens+FBn3 with one shared weight: fitted on VM w=0.36, on V1 w=0.20 (the ridge helps more in May). With the 00 UTC fix inside the blend, fully cross-fitted analog V1 0.47838 (+0.0039 vs C1 analog) / VM 0.42682 (+0.0099). PCA on top is neutral (−0.0005/+0.0005), dropped. Candidates (no PCA): **C11a** w=0.28 (mean) sha256 2ae7263e…, **C11b** w=0.20 (June-fitted) sha256 aa6c0f6d…; FBn3_full fitted on all training hours (16.6 min CPU). To submit after 2026-11-28 00:00 UTC.
- L39 (T14, dac23ae): 2 seeds × V1/VM on Colab T4 (~2.1 h). --hourembed 16 (FiLM) +0.0010/+0.0005 V1, −0.0003/0.0000 VM (00 UTC error 0.171→0.142 but other hours unchanged); --xbias 5 −0.0030/−0.0035 V1, +0.0053/+0.0057 VM (opposite signs, not transferable); forward lags −2..4 and up to +7 hurt on both folds. Default path proven unchanged (t10_check 17 fields identical; 1-epoch outputs byte-identical). No C12.
- L40 (T15, 3203265): private dataset rodrigopiantoanton/bh-weights (isPrivate true; anonymous 403) with 20 fp16 members, manifest, windfix00.npy, norm_stats.npz, pca_k75.npz. Notebook TARGET C10|C1; predict-only locally (67 min CPU) and on Kaggle (kernel bh-t15-predict, 2× T4, 507 s) both match C10.csv within one float16 step (max |Δ| RH 0.005, T 0.008).
- L41 (T16 design): three directions for "Nina Alerta" (product concept from docs/INVESTIGACION.md §3, multi-hazard scope) in design/nina-alerta/ under the session project root (/home/rodrigo/design/nina-alerta/): 01-mapa-territorio.html (authority, 1440×900: 3 km hazard map with 72 h slider and ranked districts), 02-mi-lugar-movil.html (producer, 390×844: one place, plain actions, burn window, 72 h strips, WhatsApp/Telegram sign-up), 03-boletin-y-bot.html (authority daily bulletin matrix district × hazard × day + bot conversation). Illustrative example values, not model output. Checked: JS syntax, no external URLs, headless Chrome screenshots. Waiting for the user to choose.
- L43 (user): S14 — the three neutral directions "le falta personalidad"; T16 is reordered as T18 (research) → T19 (images) → T20 (canvas of the liked ones).
- L44 (T18, T19): cultural research summarized in docs/IDENTIDAD.md (Chavín, Recuay, Moche, Chimú, Inca, Áncash textiles + chicha; Quechua words with verification status; name alternatives, Chaski recommended; respectful-use do/don't from Ley 28296 and Ley 27811; accessibility). Six image proposals generated in Google Flow (Nano Banana Pro, free; project https://flow.google.com/project/fbe706be-c11b-401f-a836-6598494ada55) and saved in /home/rodrigo/design/nina-alerta-propuestas/ (1 Lanzón/Chavín, 2 Kaolin/Recuay, 3 Línea fina/Moche, 4 Muro de barro/Chimú, 5 Quipu/Inca, 6 Pallay chicha, plus 0-hoja-de-propuestas.jpg contact sheet and a Chavín variant). Flow moved to flow.google.com: the first call hit UNKNOWN_UI_CHANGE, flow_discover_ui refreshed the selectors and the retry worked. Waiting for the user's picks (T20).
- L45 (user): "me gusto el 3 y 4" → T20: canvas design/nina-alerta-cultural/ (session project root) with 01-linea-fina-productor (390×844), 02-muro-de-barro-productor (390×844), 03-linea-fina-autoridad (1440×900), 04-muro-de-barro-autoridad (1440×900). Original fineline / adobe-frieze motifs, information on flat high-contrast panels, levels with number + shape (dots / wave rows / pills), credits line per culture. Checked: JS syntax, no external URLs, headless Chrome screenshots. Name kept as "Nina Alerta" until the user decides (Chaski suggested).
- L46 [BUG fixed]: the 00:01 UTC submission job reported FAILED with 5 retries: the upload from this PC runs at ~40–60 kB/s, so the 27 MB CSV needs ~9 min and the 120 s timeout killed every attempt (the check also read only the last line, a Python warning). Nothing reached Kaggle. Relaunched with a 30 min timeout and a grep for "Successfully" over the whole output.
- L42: C11b and C11a scheduled for 2026-11-28 00:01 UTC (background job). Independent verify of T13/T14 (dac23ae and C11b recompute) PASS: unet.py defaults byte-identical, C11b = blend then fix, cross-fitted analog confirmed.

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

### Third pass: wind and season shift, multilingual (2026-11-26)

| # | Technique | Source | Status |
|---|---|---|---|
| R15 | Covariate-shift sample weights: a classifier separates training GFS from target-period GFS; weight = p/(1−p); also a weighted bias. Generalizes the "+June" gain | Rasp & Lerch 2018 https://arxiv.org/pdf/1805.09091 · Shifts https://arxiv.org/pdf/2107.07455 | implemented (`--shiftw`, `--shiftbias`) |
| R16 | Ensembles gain about 2× more under shift (−9% vs −5% RMSE) | Shifts benchmark Table 9 | in use |
| R17 | Analog ensemble (AnEn) as a non-neural blend member; competitive with a CNN for WRF wind | Rozoff & Alessandrini 2022 · https://github.com/Weiming-Hu/AnalogsEnsemble | pending |
| R18 | Wind residual in the GFS-wind-aligned frame (along/cross), plus direction-aware inputs | DEVINE improved, Helbig 2026 https://egusphere.copernicus.org/preprints/2026/egusphere-2026-5871/ | implemented (`--rotframe`) |
| R19 | Direction-dependent exposure Sx and multi-scale TPI | Wind-Topo https://rmets.onlinelibrary.wiley.com/doi/10.1002/qj.4265 · Winstral 2017 https://doi.org/10.1175/jhm-d-16-0054.1 | pending |
| R20 | Cordillera Blanca diurnal valley winds (up-valley peak 16 LT, down-valley at night); dry-season NE winds | Rosales 2022 https://www.mdpi.com/2073-4433/13/2/344 | context |
| R21 | Separate CNNs for wind direction and speed beat a joint model | Dupuy 2023 https://npg.copernicus.org/articles/30/553/2023/ | pending |
| R22 | Pseudo-labels only as distillation of a strong ensemble; validate on June with June held out | Self-learning literature (classification only) | **works**: P_v1 0.4691 vs 0.4633 |
| R23 | Predict dewpoint depression or q and convert to RH (thermodynamic consistency) | Zanetta 2023 https://arxiv.org/abs/2212.04487 | low priority |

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
| U4 | B_s1 / B_s2 (seeds) | 0.4568 / 0.4618 | 9.16 / 9.19 | 0.94 / 0.93 | 1.68 / 1.65 | 1.53 / 1.52 | Seed noise ±0.004 |
| U5 | B_w64 (width 64, 8.2M params) | 0.4629 | 9.14 | 0.92 | 1.65 | 1.52 | Capacity: small gain |
| U6 | B_ep80 | 0.4350 | 9.71 | 0.95 | 1.75 | 1.60 | Overfits the wet season: peak at ep 40 (0.4593), then declines |
| U7 | B_wind (flow-dependent terrain channels) | 0.4557 | 9.30 | 0.93 | 1.68 | 1.54 | R4: no gain in the U-Net |
| U8 | B_drop2 (dropout 0.2, wd 0.05) | 0.4568 | 9.35 | 0.94 | 1.66 | 1.52 | Neutral |
| BL2 | Mean of 7 U-Nets (+10% LightGBM) | 0.4713 (0.4723) | 9.00 | 0.91 | 1.62 | 1.49 | R7: ensembling +0.01 |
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
