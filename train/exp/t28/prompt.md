You are the deep investigator for team "Become human" in the Kaggle competition hackathon-ia-pucp-2026 (hourly GFS 0.25 deg 17x13 -> WRF 3 km 70x35 over Ancash / Cordillera Blanca, Peru; variables RH, T, U, V; metric 1 - 1/4 * sum_v RMSE_v / C_v scored at 00, 03, ..., 21 UTC; training Feb-Jun 2024, test 2024-07-02..08-04; public LB ~30% of test days, private ~70% decides; competition closes 2026-12-08).

Spec: odd/tasks/model-iteration.md, task T28, specs S7 and S17. The repository is /home/rodrigo/become-human-hackathon-ia-pucp (your working directory). Read that file entirely first: Specs, Tasks, the whole Log L1-L58, the research tables and the experiments table. Everything listed there was already tried or decided; do not propose it again unless you show with numbers why the earlier test was flawed.

The owner's request (S17, verbatim): "se que vamos a seguir en 50 busco aunquesea llegar a 51 ya hay gente en 52 por eso mande a que investigaras como hacer eso llegar o superar el 52 dale manda feble 5.2 investiga bien porga no seas pendeibis"

State: our best public LB is 0.50006 (#13). #1 SciTeX 0.52340 (35 entries), #2 wslm 0.51739, #3 AmanecerEterno 0.51291 (12 entries), La FLDSMDFR 0.51286 (9 entries). Reaching 0.52 needs about -4.7% relative RMSE. Our best model C11b = 0.80 x mean of 20 residual U-Nets (train/exp/unet.py) + 0.20 x per-pixel joint ridge with a 3x3 GFS neighbourhood (train/exp/fam2/fam_b.py) + a 00 UTC fix. New today (L54-L57): WRF is a series of independent 24 h cold-start runs initialised at 00 UTC from GFS; a dedicated 00 UTC model (train/exp/t25/h00.py) adds +0.0028 V1 / +0.0024 VM; a LightGBM member (train/exp/t22b/) and an analog-corrected ridge (train/exp/t22a/) each add about +0.003 at fixed weights. Same-family U-Net tweaks are exhausted. The only big jumps came from a different model family and from understanding the data (the cold start).

Your job: find what is worth +0.01 to +0.02 and prove as much as you can with computation on our validation folds V1 (June held out) and VM (May held out) (fold definitions in train/exp/common.py; scoring in common.score; cross-fitted protocol in train/exp/fam2/t21_eval.py; importable fitter in train/exp/t25/fitter.py; existing validation predictions under train/exp/out/). Think from first principles about what a strong team does differently. Directions to examine (add your own):
1. The cold-start structure beyond 00 UTC: spin-up over 01-06 UTC; modelling by hour-since-init; a sequence model that carries a state through the run from the 00 UTC initial condition with hourly GFS forcing (ConvGRU/ConvLSTM over the day); whole-run GFS context (00-23 UTC of the same run) as input for every hour, which is allowed because the test inputs contain all hours of each day; per-run normalisation and run-level augmentation.
2. Where the remaining error lives: a per hour x variable x region error table of the current best analog (C13h-like: C11b blend with the 00 UTC model), and an upper bound per lever.
3. Input forensics: Open-Meteo stitches GFS cycles at 00/06/12/18 UTC and may apply elevation correction to T; anything in X usable that we ignore.
4. Architectures and training recipes used in 2024-2026 downscaling and WRF-emulation work (and competitions) that beat a residual U-Net plus ridge with ~120 training days; what a strong team would do in 10 days with Kaggle T4/P100 GPUs.
5. Final-pair selection for the private LB.

Rules:
- Read-only on the repository: do not modify, create or delete any file inside /home/rodrigo/become-human-hackathon-ia-pucp, do not commit, do not submit to Kaggle, do not run kaggle or colab commands.
- You may write and run analysis scripts only under /tmp/fable/ with the repo venv: /home/rodrigo/become-human-hackathon-ia-pucp/.venv/bin/python. No GPU here. Keep each process under 3 GB RSS (15 GiB PC, earlyoom kills processes); prefer float32, memmaps and per-fold work. Small quick prototypes on CPU are welcome (e.g., ridge or tiny models on the run structure) to measure a lever's sign and size.
- Use web search for literature and public information.

Deliverable: write the final report to /tmp/fable/REPORT.md and print it at the end, in English, at most ~2,500 words:
(1) a ranked plan to +0.01 to +0.02 with measured evidence where you could compute it (V1 and VM numbers), expected gain, GPU cost, risk;
(2) the single best experiment to run first, specified precisely enough for a worker to implement (inputs, target, architecture, training recipe, validation, pass bar);
(3) which earlier conclusions in the Log are wrong;
(4) what you could not verify.
