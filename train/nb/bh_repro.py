"""Helpers for train/submission_notebook.ipynb (reproduction of submissions C1, C10 = C1 + PCA projection,
C15a = 0.60 ens20 + 0.40 zoo8 + the 00 UTC cold-start model, and C17b = per-variable weights on
[ens20, zoo5, LGBr] + the same 00 UTC model).

Nothing here re-implements the feature pipeline: training calls train/exp/unet.py as a subprocess with each
member's stored args, and inference executes the setup part of the same unet.py (data, baseline,
normalization, features, model class) with those args, cuts the training loop off, loads the saved weights
and calls unet.py's own `predict` (the pattern of train/exp/t9_infer.py). The 00 UTC wind fix uses
`wind_map` / `apply_fix` from train/exp/t8_eval.py, the PCA projection of C10 uses `Proj` from
train/exp/t12_pca.py, the submission writer is train/common.py's.
C15a reuses the experiment code too: FBn3_full is train/exp/fam2/fam_b.py run as a subprocess with its stored args,
the 7 hour-local ridges are `member` / `zoo8` of train/exp/t29/zoo.py, the 00 UTC model is train/exp/t25/h00.py, and
the final combination follows `assemble` of train/exp/t22d/t22d_build.py (the path t29_build.py used for C15a).
C17b (train/exp/t41/t41_build.py): zoo5 is `zoo5` of train/exp/t41/zoo5_full.py over 5 of the zoo members; LGBr is
the prediction step of train/exp/t22b/t22b_lgb.py (its setup part executed with --ctx full, the trained boosters
loaded instead of trained); the per-variable coefficients go through the same `assemble` (t22d_build.py).
C18a (train/exp/t52/t52_build.py) is C17b with the U-Net slot 0.5 ens20 + 0.5 Da; Da's inference and training are
in train/nb/da_repro.py (the predict path of train/exp/t46/dualnet.py).
"""
import gc, glob, hashlib, json, os, subprocess, sys, threading, time
import numpy as np

NORM_KEYS = ("corr", "mu_g", "sd_g", "mu_x", "sd_x")
CUT_MARKERS = ("\nva_i = np.where(va)[0]\nhist = []", "\nfor ep in range(a.epochs):")
PARSE_LINE = "a = p.parse_args()"
PCA_FILE = "pca_k{k}.npz"


# ---------------------------------------------------------------- environment
def find_root():
    """Repository root = first directory that holds train/common.py and train/exp/unet.py.
    Local: the current directory or its parents (works from the repo root or from train/).
    Kaggle: /kaggle/working/bh (code written by the push bootstrap) or a dataset under /kaggle/input."""
    here = os.path.abspath(os.getcwd())
    cands = [here, os.path.dirname(here), os.path.dirname(os.path.dirname(here)), "/kaggle/working/bh"]
    cands += sorted(os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/train/common.py", recursive=True))
    for c in cands:
        if os.path.isfile(os.path.join(c, "train", "common.py")) and os.path.isfile(os.path.join(c, "train", "exp", "unet.py")):
            return c
    raise FileNotFoundError("repository root with train/common.py and train/exp/unet.py not found")


def on_kaggle():
    return os.path.isdir("/kaggle/input")


def find_models(root, weights=True):
    """Directory with manifest.json (and, if weights, every member's .pt): $BH_MODELS, then the repository's
    models/, then any attached Kaggle dataset under /kaggle/input. Returned relative to root when inside it."""
    env = os.environ.get("BH_MODELS")
    cands = ([env] if env else []) + [os.path.join(root, "models")]
    cands += sorted(os.path.dirname(p) for p in glob.glob("/kaggle/input/**/manifest.json", recursive=True))
    for c in cands:
        mf = os.path.join(c, "manifest.json")
        if not os.path.isfile(mf):
            continue
        if weights and not all(os.path.isfile(os.path.join(c, m["file"])) for m in json.load(open(mf))["members"]):
            continue
        rel = os.path.relpath(os.path.abspath(c), os.path.abspath(root))
        return c if rel.startswith("..") else rel
    raise FileNotFoundError("models/ with manifest.json" + (" and the member weights" if weights else "") +
                            " not found (attach the weights dataset on Kaggle)")


def setup_paths(root):
    for sub in (os.path.join("train", "exp", "t41"), os.path.join("train", "exp", "t25"),
                os.path.join("train", "exp", "t29"), "train", os.path.join("train", "exp"), os.path.join("train", "nb")):
        p = os.path.join(root, sub)
        if p not in sys.path:
            sys.path.insert(0, p)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- members
def variant(args):
    """Members share normalization statistics when they share the GFS base (thermo or plain)."""
    return "thermo" if args.get("thermo") else "plain"


def member_cli(root, args, out_dir, epochs=None, script=os.path.join("train", "exp", "unet.py")):
    """Command line of train/exp/unet.py (or another experiment script) rebuilt from its stored (parsed) args."""
    src = open(os.path.join(root, script)).read()
    cmd = [sys.executable, os.path.join(root, script), "--out", out_dir]
    for k, v in args.items():
        if k == "out" or v is None or v is False or v == "":
            continue
        if k == "epochs" and epochs is not None:
            v = epochs
        opt = "--" + k.replace("_", "-")
        assert f'"{opt}"' in src, f"{os.path.basename(script)} has no option {opt}"
        cmd += [opt] if v is True else [f"{opt}={v}"]
    return cmd


def train_members(root, members, out_dir, epochs=None, log=print, script=os.path.join("train", "exp", "unet.py")):
    """Train members with unet.py (or another experiment script with the same CLI conventions, e.g. the Da nets of
    train/exp/t46/dualnet.py), one queue per GPU in parallel (longest jobs first). Returns {name: exit code}."""
    import torch
    ngpu = max(1, torch.cuda.device_count())
    order = sorted(members, key=lambda m: -m.get("minutes_t4", 0))
    queues = [[] for _ in range(ngpu)]
    load = [0.0] * ngpu
    for m in order:                                   # greedy balance by the T4 minutes of the original run
        g = int(np.argmin(load)); queues[g].append(m); load[g] += m.get("minutes_t4", 1)
    codes, lock = {}, threading.Lock()
    os.makedirs(out_dir, exist_ok=True)

    def run(gpu, q):
        for m in q:
            cmd = member_cli(root, m["args"], out_dir, epochs, script=script)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            t0 = time.time()
            with open(os.path.join(out_dir, f"{m['name']}.log"), "w") as fh:
                rc = subprocess.run(cmd, cwd=root, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
            with lock:
                codes[m["name"]] = rc
                log(f"[gpu{gpu}] {m['name']}: exit {rc} ({(time.time() - t0) / 60:.1f} min)")

    ts = [threading.Thread(target=run, args=(g, q)) for g, q in enumerate(queues) if q]
    [t.start() for t in ts]
    [t.join() for t in ts]
    return codes


def export_fp16(src_pt, dst_pt):
    """Save a unet.py EMA state dict in float16 (half the size; inference casts back to float32)."""
    import torch
    sd = torch.load(src_pt, map_location="cpu")
    torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in sd.items()}, dst_pt)
    return sha256(dst_pt)


# ---------------------------------------------------------------- inference with the exact unet.py pipeline
def build_pipeline(root, args, out_dir):
    """Execute the setup part of train/exp/unet.py with the member's args; returns its namespace."""
    path = os.path.join(root, "train", "exp", "unet.py")
    src = open(path).read()
    cut = next((src.index(m) for m in CUT_MARKERS if m in src), None)
    assert cut is not None, "training-loop marker not found in unet.py"
    head = src[:cut]
    assert head.count(PARSE_LINE) == 1, "unet.py argument parsing changed"
    head = head.replace(PARSE_LINE, "a = p.parse_args(['--name', _ARGS['name']])\n"
                                    "for _k, _v in _ARGS.items(): setattr(a, _k, _v)\na.out = _OUTDIR")
    g = {"__name__": "unet_pipeline", "__file__": path, "_ARGS": dict(args), "_OUTDIR": out_dir}
    exec(compile(head, path, "exec"), g)
    return g


def norm_stats(g):
    return {k: np.asarray(g[k], np.float32) for k in NORM_KEYS}


def predict_member(root, args, weights, out_dir, ref_norm=None):
    """Test-period prediction (n_test,70,35,4) float32 of one member from its (fp16) weights.
    If ref_norm is given, the normalization recomputed from the official training data must match it."""
    import torch
    g = build_pipeline(root, args, out_dir)
    if ref_norm is not None:
        for k in NORM_KEYS:
            assert np.allclose(g[k], ref_norm[k], rtol=1e-5, atol=1e-5), f"{args['name']}: normalization {k} differs from models/"
    sd = torch.load(weights, map_location="cpu")
    g["ema"].load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})
    g["ema"].eval()
    ntr, nall = g["ntr"], len(g["tall"])
    P = g["predict"](g["ema"], np.arange(ntr, nall))
    stats = norm_stats(g)
    g.clear(); del g; gc.collect()
    # unet.py stores each member's test prediction in float16 (<name>_test.npy) and C1 averaged those files
    return P.astype(np.float16).astype(np.float32), stats


# ---------------------------------------------------------------- 00 UTC wind fix (t8_eval.py)
def fit_windfix(d):
    """Per-pixel linear map of WRF U,V on interpolated GFS U,V fitted on ALL training 00 UTC hours (t8_build.py)."""
    from common import gfs_to_wrf
    from t8_eval import wind_map
    fn = wind_map(gfs_to_wrf(d["Xtr"], d), d["ttr"], d["Ytr"], np.ones(len(d["ttr"]), bool), (0,))
    return fn


def windfix_weights(fn):
    return fn.__closure__[fn.__code__.co_freevars.index("W")].cell_contents


def use_windfix_weights(fn, W):
    """Make the fitted t8_eval predictor use the given (saved) coefficients."""
    fn.__closure__[fn.__code__.co_freevars.index("W")].cell_contents = W
    return fn


def finish(P, d, fn, alpha):
    """Apply the 00 UTC fix blend and clip RH exactly as t8_build.py did for C1."""
    from common import gfs_to_wrf
    from t8_eval import apply_fix
    if alpha:
        P = apply_fix(P, d["tte"], fn(gfs_to_wrf(d["Xte"], d), d["tte"]), alpha)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


# ---------------------------------------------------------------- PCA projection of C10 (t12_pca.py)
def fit_pca(d, k):
    """t12_pca.Proj on ALL training WRF fields (space raw, per-pixel centre), as t12_pca.py build did for C10.
    Returns the centre mu (70,35,4) and the top-k components V (4, 2450, k), float32."""
    from t12_pca import Proj
    pr = Proj(d["Ytr"], None, d["ttr"], "raw", "pixel")       # space raw never reads the GFS fields
    mu, V = pr.mu[0].copy(), np.stack([pr.V[v][:, :k] for v in range(4)])
    del pr; gc.collect()
    return mu, V


def load_pca(path):
    z = np.load(path)
    return z["mu"], z["V"]


def apply_pca(P, t, mu, V):
    """t12_pca.Proj.apply with the given centre and components: every variable P_k = mu + (P - mu) V V^T,
    then RH clipped to [0, 100]."""
    from t12_pca import Proj
    pr = Proj.__new__(Proj)
    pr.space, pr.center, pr.bias, pr.mu, pr.V = "raw", "pixel", None, mu[None], list(V)
    return pr.apply(P, None, t, V.shape[2], range(4))


def pca_agreement(V1, V2):
    """Per variable, the smallest cosine of the principal angles between two k-dim bases (1 = same subspace)."""
    return [float(np.linalg.svd(a.T.astype(np.float64) @ b.astype(np.float64), compute_uv=False).min())
            for a, b in zip(V1, V2)]


# ---------------------------------------------------------------- C15a (t29_build.py): ridge members + 00 UTC model
def fit_fbn3(root, args, out_dir, log=print):
    """FBn3_full: run train/exp/fam2/fam_b.py with its stored args (split=full: lambda per variable chosen on the last
    30 training days, then refit on all training hours; predicts the test). Returns the test prediction as float32
    from the float16 file fam_b.py writes, RH clipped (t22d_build.clipped / zoo.load_fbn3), and the run's json."""
    assert args["split"] == "full", args
    os.makedirs(out_dir, exist_ok=True)
    cmd = member_cli(root, args, out_dir, script=os.path.join("train", "exp", "fam2", "fam_b.py"))
    t0 = time.time()
    logf = os.path.join(out_dir, f"{args['name']}.log")
    with open(logf, "w") as fh:
        rc = subprocess.run(cmd, cwd=root, stdout=fh, stderr=subprocess.STDOUT).returncode
    assert rc == 0, f"fam_b.py exit {rc}:\n" + open(logf).read()[-2000:]
    log(f"{args['name']}: fam_b.py done in {(time.time() - t0) / 60:.1f} min")
    F = np.load(os.path.join(out_dir, f"{args['name']}_test.npy")).astype(np.float32)
    F[..., 0] = np.clip(F[..., 0], 0, 100)
    return F, json.load(open(os.path.join(out_dir, f"{args['name']}.json")))


def fit_zoo_members(d, names=None, log=print):
    """Hour-local ridges of train/exp/t29/zoo.py (`ZOO`, all of them or `names`, in ZOO order) refitted on ALL training
    hours (deterministic, float64 solve), predicting the test: ({name: P}, {name: seconds}). NaN at unscored hours."""
    import zoo as Z
    ctx = Z.Context(d)
    tri, pri = ctx.rows("full")
    Ms, secs = {}, {}
    for n, c in Z.ZOO.items():
        if names is not None and n not in names:
            continue
        t0 = time.time()
        Ms[n] = Z.member(ctx, tri, pri, **c)
        secs[n] = round(time.time() - t0, 1)
        log(f"zoo {n}: {secs[n]} s | max RSS {Z.rss_mb():.0f} MB")
    del ctx; gc.collect()
    return Ms, secs


def fit_zoo8(d, fbn3, log=print):
    """The 7 hour-local ridges of train/exp/t29/zoo.py refitted on ALL training hours (deterministic, float64 solve),
    predicting the test; zoo8 = equal mean of the 7 members and FBn3, RH clipped (zoo.zoo8). NaN at unscored hours."""
    import zoo as Z
    Ms, secs = fit_zoo_members(d, log=log)
    return Z.zoo8(list(Ms.values()), fbn3), secs


def fit_zoo5(d, log=print):
    """zoo5 of C17b: train/exp/t41/zoo5_full.zoo5 (equal float32 mean of HLc5, HLd_tau30, HLg_lag6, GLtau30, HLf_lag0,
    RH clipped) over the full-data refit of those 5 members. NaN at unscored hours."""
    from zoo5_full import zoo5, Z5
    Ms, secs = fit_zoo_members(d, Z5, log=log)
    assert sorted(Ms) == sorted(Z5), list(Ms)
    return zoo5(Ms), secs


# ---------------------------------------------------------------- C17b: LGBr (train/exp/t22b/t22b_lgb.py)
LGB_SCRIPT = os.path.join("train", "exp", "t22b", "t22b_lgb.py")
LGB_CUT = "\ns_fit, s_es, s_all = sample("
LGB_EDITS = (("a = p.parse_args()", "a = p.parse_args(_ARGV)"), ("d = load()", "d = _D"), ("z = np.load(a.oof)", "z = _OOF"))


def cpu_threads():
    """CPUs this process may use (respects taskset / cgroup affinity, unlike os.cpu_count())."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()


def find_lgbr(root, models_dir, files):
    """Paths of the 4 LGBr boosters {var: path}, each checked against its sha256 in `files` ({file name: sha256}):
    first models_dir, then the repository's models/, then $BH_LGBR, then any Kaggle input (the private kernel output
    rodrigopiantoanton/bh-t22b-full attached as a kernel source, or a dataset)."""
    cands = [models_dir, os.path.join(root, "models")] + ([os.environ["BH_LGBR"]] if os.environ.get("BH_LGBR") else [])
    first = next(iter(files))
    cands += sorted(os.path.dirname(p) for p in glob.glob(f"/kaggle/input/**/{first}", recursive=True))
    for c in cands:
        if all(os.path.isfile(os.path.join(c, f)) for f in files):
            for f, sha in files.items():
                assert sha256(os.path.join(c, f)) == sha, f"{c}/{f}: sha256 mismatch"
            return {f.rsplit("_", 1)[1][:-4]: os.path.join(c, f) for f in files}
    raise FileNotFoundError("LGBr boosters " + ", ".join(files) + " not found (on Kaggle attach the private kernel "
                            "output rodrigopiantoanton/bh-t22b-full as an input)")


def lgb_pipeline(root, d, fbn3_test, argv):
    """Execute the setup part of train/exp/t22b/t22b_lgb.py (data, terrain, 140 features `feats`, `base`) with argv,
    the already loaded official data d, and as ridge file the full-context FBn3: at test time t22b_lgb.py reads only
    the TEST rows of FBn3oof_full.npz, which T23's ridge_oof.py fills with the ridge fitted on all training hours,
    i.e. FBn3_full's test prediction (float16, RH clipped; bitwise equal, checked in the development repo). The
    training rows of that file (out-of-fold) are only needed to train, so here they are NaN."""
    path = os.path.join(root, LGB_SCRIPT)
    src = open(path).read()
    assert src.count(LGB_CUT) == 1, "training marker not found in t22b_lgb.py"
    head = src[:src.index(LGB_CUT)]
    for old, new in LGB_EDITS:
        assert head.count(old) == 1, f"t22b_lgb.py changed: {old}"
        head = head.replace(old, new)
    tall = np.concatenate([d["ttr"], d["tte"]])
    P = np.full((len(tall),) + fbn3_test.shape[1:], np.nan, np.float16)
    P[len(d["ttr"]):] = fbn3_test.astype(np.float16)
    assert np.array_equal(P[len(d["ttr"]):].astype(np.float32), fbn3_test), "FBn3 test prediction is not float16"
    g = {"__name__": "t22b_pipeline", "__file__": path, "_ARGV": list(argv), "_D": d,
         "_OOF": {"P": P, "t": tall, "split": np.array("full")}}
    exec(compile(head, path, "exec"), g)
    return g


def predict_lgbr(root, d, fbn3_test, boosters, out_dir, threads=None, log=print):
    """LGBr_full test prediction (n_test, 70, 35, 4) on the scored hours (NaN elsewhere): FBn3 + the LightGBM residual
    of each variable, with the exact prediction loop of t22b_lgb.py (24 hours per batch), RH clipped, stored in
    float16 as t22b_lgb.py saved LGBr_full_test.npy, then read back as float32 with RH clipped (t22d_build.clipped)."""
    import lightgbm as lgb
    from common import hours, VARS
    threads = threads or cpu_threads()
    g = lgb_pipeline(root, d, fbn3_test, ["--ctx", "full", "--targets", "ridge", "--oof", "(in memory)",
                                          "--out", out_dir, "--threads", str(threads)])
    models = [lgb.Booster(model_file=boosters[v]) for v in VARS]
    ntr, NP, base, feats = g["ntr"], g["NP"], g["base"], g["feats"]
    rows = g["pred_sets"]["test"]
    keep = hours(g["tall"][rows]) % 3 == 0                        # only the scored hours are needed (rows independent)
    rows = rows[keep]
    P = np.empty((len(rows), NP, 4), np.float32)
    allp = np.arange(NP)
    t0 = time.time()
    for s0 in range(0, len(rows), 24):
        rr = rows[s0:s0 + 24]
        si, pi = np.repeat(rr, NP), np.tile(allp, len(rr))
        F = feats(si, pi)
        assert np.isfinite(F).all(), "non-finite LGBr features"
        res_ = np.stack([m.predict(F, num_threads=threads) for m in models], 1)
        P[s0:s0 + len(rr)] = (base("ridge", si, pi) + res_).reshape(len(rr), NP, 4)
    log(f"LGBr: {len(rows)} scored test hours predicted in {(time.time() - t0) / 60:.1f} min ({threads} threads)")
    P = P.reshape(len(rows), 70, 35, 4)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    Q = np.full((len(d["tte"]), 70, 35, 4), np.nan, np.float32)
    Q[keep] = P.astype(np.float16).astype(np.float32)
    Q[..., 0] = np.clip(Q[..., 0], 0, 100)
    g.clear(); del g, models; gc.collect()
    return Q


def fit_lgbr(root, args, fam2_dir, out_dir, log=print):
    """Train mode: T23's ridge_oof.py (out-of-fold FBn3 of the full context, lambdas from fam2_dir/FBn3_full.json),
    then t22b_lgb.py --ctx full --targets ridge with the stored args (fixed seed, deterministic LightGBM).
    Returns {var: booster path}."""
    os.makedirs(out_dir, exist_ok=True)
    for script, extra in ((os.path.join("train", "exp", "t23", "ridge_oof.py"),
                           ["--contexts", "full", "--fam2", fam2_dir, "--out", out_dir]),
                          (LGB_SCRIPT, member_cli(root, dict(args, oof=os.path.join(out_dir, "FBn3oof_full.npz")),
                                                  out_dir, script=LGB_SCRIPT)[2:])):
        cmd = [sys.executable, os.path.join(root, script)] + extra
        logf = os.path.join(out_dir, os.path.basename(script)[:-3] + ".log")
        t0 = time.time()
        with open(logf, "w") as fh:
            rc = subprocess.run(cmd, cwd=root, stdout=fh, stderr=subprocess.STDOUT).returncode
        assert rc == 0, f"{script} exit {rc}:\n" + open(logf).read()[-2000:]
        log(f"{os.path.basename(script)} done in {(time.time() - t0) / 60:.1f} min")
    return {v: os.path.join(out_dir, f"LGBr_full_{v}.txt") for v in ("RH", "T", "U", "V")}


def fit_h00(d, lam=0.01):
    """00 UTC cold-start model (train/exp/t25/h00.py) fitted on ALL training 00 UTC frames, as t25_build.py did."""
    import h00 as H
    from common import gfs_to_wrf, hours
    return H.fit_h00(d, gfs_to_wrf(d["Xtr"], d), hours(d["ttr"]) == 0, lam=lam, rh_phys=False)


def h00_agreement(m1, m2):
    """Max |difference| between two fitted 00 UTC models over every array (0 = identical)."""
    return max(float(np.abs(np.asarray(m1[k], np.float64) - np.asarray(m2[k], np.float64)).max())
               for k in m1 if k in m2 and np.asarray(m1[k]).dtype.kind in "fi")


def predict_h00(m, d):
    """00 UTC model prediction for the test 00 UTC frames (n00, 70, 35, 4), as t29_build.py."""
    import h00 as H
    from common import gfs_to_wrf, hours
    j0 = hours(d["tte"]) == 0
    return H.predict_h00(m, d["Xte"][j0], gfs_to_wrf(d["Xte"], d)[j0])


def blend(Ps, W):
    """train/exp/fam2/fam_c11.blend: per-variable weights W (4, M), RH clipped."""
    P = sum(Ps[i] * W[:, i].astype(np.float32) for i in range(len(Ps)))
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def assemble_coef(Ps, Cf, H0, tte):
    """train/exp/t22d/t22d_build.assemble (used by t41_build.py for C17b): coefficients Cf (8 scored hours, 4 variables,
    M + 1) on [Ps..., h00]; at 00 UTC final = alpha_v * H0 + (1 - alpha_v) * blend(Cf[0, :, :M] / (1 - alpha)), with
    alpha = Cf[0, :, M]; at the other scored hours final = blend(Cf[b, :, :M]); then RH clipped. NaN at unscored hours."""
    from common import hours
    hte = hours(tte)
    Cf = np.asarray(Cf, np.float64)
    M = len(Ps)
    assert Cf.shape == (8, 4, M + 1), Cf.shape
    alpha = Cf[0, :, M]
    Q = np.full_like(Ps[0], np.nan)
    for b, hh in enumerate(range(0, 24, 3)):
        m = hte == hh
        if b == 0:
            B0 = blend([P[m] for P in Ps], Cf[0, :, :M] / (1 - alpha)[:, None])
            Q[m] = alpha.astype(np.float32) * H0 + (1 - alpha).astype(np.float32) * B0
        else:
            Q[m] = blend([P[m] for P in Ps], Cf[b, :, :M])
    Q[..., 0] = np.clip(Q[..., 0], 0, 100)
    return Q


def assemble(Ps, w, H0, tte, alpha):
    """train/exp/t22d/t22d_build.assemble with shared member weights w (M,) at every hour: on the scored hours
    final = blend(w), except at 00 UTC final = alpha_v * H0 + (1 - alpha_v) * blend(w); then RH clipped.
    Unscored hours are NaN (write_submission never reads them)."""
    from common import hours
    hte = hours(tte)
    W = np.tile(np.asarray(w, np.float64), (4, 1))
    alpha = np.asarray(alpha, np.float64)
    Q = np.full_like(Ps[0], np.nan)
    for hh in range(0, 24, 3):
        m = hte == hh
        B = blend([P[m] for P in Ps], W)
        if hh == 0:
            Q[m] = alpha.astype(np.float32) * H0 + (1 - alpha).astype(np.float32) * B
        else:
            Q[m] = B
    Q[..., 0] = np.clip(Q[..., 0], 0, 100)
    return Q


# ---------------------------------------------------------------- checks
def check_submission(path):
    import pandas as pd
    from common import find
    s, c = pd.read_csv(find("sample_submission.csv")), pd.read_csv(path)
    return {"columns": list(c.columns) == list(s.columns), "rows": len(c) == len(s),
            "ids": bool(len(c) == len(s) and (c["id"].values == s["id"].values).all()),
            "no_nan": not c.isna().any().any()}


def find_reference(root, target, csv_sha256=None, extra=()):
    """The original submission of `target` for the optional comparison: train/exp/out/cands/<target>.csv in the
    development repository (or one of the repository-relative paths in `extra`, e.g. a kernel output fetched into the
    repository), else <target>.csv or <target>.zip (a zip holding <target>.csv) in any Kaggle input (e.g. a private
    reference dataset or kernel output). When csv_sha256 is given the CSV bytes must match it. Returns a path or None."""
    import zipfile
    cands = [os.path.join(root, "train", "exp", "out", "cands", f"{target}.{ext}") for ext in ("csv", "zip")]
    cands += [os.path.join(root, p) for p in extra]
    cands += sorted(glob.glob(f"/kaggle/input/**/{target}.csv", recursive=True))
    cands += sorted(glob.glob(f"/kaggle/input/**/{target}.zip", recursive=True))
    for c in cands:
        if not os.path.isfile(c):
            continue
        if csv_sha256:
            if c.endswith(".zip"):
                with zipfile.ZipFile(c) as z:
                    got = hashlib.sha256(z.read(f"{target}.csv")).hexdigest()
            else:
                got = sha256(c)
            assert got == csv_sha256, f"{c}: sha256 of {target}.csv differs from the manifest"
        return c
    return None


def compare_csv(path, ref):
    """Same ids/columns/rows, plus max and mean |difference| per variable."""
    import pandas as pd
    a, b = pd.read_csv(path), pd.read_csv(ref)
    out = {"columns": list(a.columns) == list(b.columns), "rows": (len(a), len(b)),
           "ids": bool(len(a) == len(b) and (a["id"].values == b["id"].values).all())}
    for v in ("RH", "T", "U", "V"):
        dif = np.abs(a[v].values - b[v].values)
        out[v] = {"max": float(dif.max()), "mean": float(dif.mean()), "share_nonzero": float((dif > 5e-4).mean())}
    return out


def load_manifest(models_dir):
    return json.load(open(os.path.join(models_dir, "manifest.json")))


def load_recipe(root, manifest, key):
    """manifest[key], or, when the weights come from an older copy of models/ (e.g. version 2 of the Kaggle dataset,
    which predates C17b), the entry of the repository's models/manifest.json with the same 20 members."""
    if key in manifest:
        return manifest[key]
    repo = load_manifest(os.path.join(root, "models"))
    assert [(m["name"], m["sha256"]) for m in repo["members"]] == [(m["name"], m["sha256"]) for m in manifest["members"]], \
        "models/manifest.json and the weights' manifest list different members"
    return repo[key]
