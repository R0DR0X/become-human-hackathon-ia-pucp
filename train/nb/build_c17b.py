"""Add the C17b recipe to models/: the "c17b" entry of models/manifest.json (per-variable coefficients on
[ens20, zoo5, LGBr, h00], zoo5 members, the LGBr boosters' sha256 and training args, sha256 of C17b.csv) and the four
LightGBM boosters LGBr_full_{RH,T,U,V}.txt (~80 MB), hard-linked from train/exp/out/t22b/ (no second copy on disk;
git-ignored by models/.gitignore).

Where the boosters come from: the private Kaggle CPU kernel rodrigopiantoanton/bh-t22b-full (T22b,
train/exp/t22b/kaggle_t22b.sh full: T23's ridge_oof.py, then t22b_lgb.py --ctx full, 88 min with 4 CPUs) wrote them
to its output; train/exp/out/t22b/ holds the downloaded copy. On Kaggle the notebook attaches that kernel output as an
input (kernel_sources) instead of re-uploading the weights dataset, and checks each file against the sha256 here.

Why the coefficients are stored as numbers: train/exp/t41/t41_build.py read them from t41_eval_coef.npz (key
'C17b|C13halpha', (8, 4, 5) on [ens, zoo8, zoo5, LGBr, h00]); zoo8 has weight 0 everywhere, so its column is dropped
(adding 0 * zoo8 never changes a float sum), the rest is copied bit for bit (JSON floats round-trip exactly).

  .venv/bin/python train/nb/build_c17b.py            # run from the repository root, ~1 min, ~1 GB

Check: assembling C17b with bh_repro.assemble_coef from the saved runs (20 member test predictions,
out/t41/zoo5_full_scored.npy, out/t22b/LGBr_full_test.npy, models/h00_full.npz) reproduces
train/exp/out/cands/C17b.csv to its 3-decimal rounding. Refuses to overwrite an existing "c17b" entry or booster.
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import bh_repro as R

R.setup_paths(ROOT)
os.chdir(ROOT)
from common import load, find, hours, VARS
from zoo5_full import Z5
import h00 as H

EXP = os.path.join(ROOT, "train", "exp", "out")
MODELS = os.path.join(ROOT, "models")
manifest = R.load_manifest(MODELS)
assert "c17b" not in manifest, "models/manifest.json already has a c17b entry"
c17 = json.load(open(os.path.join(EXP, "cands", "C17b.json")))
assert [m["name"] for m in manifest["members"]] == c17["members"]["ens"], "member list differs from C17b.json"
CF = np.load(os.path.join(EXP, "t41", "t41_eval_coef.npz"))[c17["coef_key"]]          # (8, 4, 5)
assert CF.shape == (8, 4, 5) and np.all(CF[:, :, 1] == 0), "zoo8 is not weight 0"
coef = CF[:, :, [0, 2, 3, 4]]                                                         # [ens20, zoo5, LGBr, h00]
W, alpha = coef[1, :, :3], coef[0, :, 3]
assert np.array_equal(coef[1:], np.broadcast_to(coef[1:2], coef[1:].shape)), "weights differ between hours"
assert np.allclose(W, np.asarray(c17["W_var_x_ens_zoo8_zoo5_LGBr"])[:, [0, 2, 3]]), W
assert np.allclose(alpha, c17["alpha00_RH_T_U_V"], atol=1e-4)
assert np.allclose(alpha, list(manifest["c15a"]["alpha00"].values())), "00 UTC alphas differ from C15a's (C13h)"
assert json.loads(json.dumps(coef.tolist())) == coef.tolist()

# LGBr boosters: hard links into models/
lj = json.load(open(os.path.join(EXP, "t22b", "LGBr_full.json")))
assert lj["ctx"] == "full" and lj["target"] == "ridge", lj["name"]
files = {}
for v in VARS:
    f = f"LGBr_full_{v}.txt"
    src, dst = os.path.join(EXP, "t22b", f), os.path.join(MODELS, f)
    files[f] = R.sha256(src)
    if os.path.exists(dst):
        assert R.sha256(dst) == files[f], f"{dst} exists and differs"
    else:
        os.link(src, dst)
print("LGBr boosters:", files, flush=True)

# C17b check from the saved runs (the same inputs t41_build.py used)
d = load()
tte = d["tte"]
ms = hours(tte) % 3 == 0
ens = None
for n in c17["members"]["ens"]:
    x = np.load(os.path.join(EXP, f"{n}_test.npy")).astype(np.float32)
    ens = x if ens is None else ens + x
ens /= len(c17["members"]["ens"])
z5 = np.full(ens.shape, np.nan, np.float32)
z5[ms] = np.load(os.path.join(EXP, "t41", "zoo5_full_scored.npy"))
z5[..., 0] = np.clip(z5[..., 0], 0, 100)
lg = np.load(os.path.join(EXP, "t22b", "LGBr_full_test.npy")).astype(np.float32)
lg[..., 0] = np.clip(lg[..., 0], 0, 100)
H0 = R.predict_h00(H.load_h00(os.path.join(MODELS, manifest["c15a"]["h00"]["file"])), d)
Q = R.assemble_coef([ens, z5, lg], coef, H0, tte)
ref = pd.read_csv(os.path.join(EXP, "cands", "C17b.csv"))
sample = pd.read_csv(find("sample_submission.csv"))
pos = {k: i for i, k in enumerate(tte)}
parts = sample["id"].str.split("_", expand=True)
ti, r, c = parts[0].map(pos).values, parts[1].astype(int).values, parts[2].astype(int).values
err = {v: float(np.abs(Q[ti, r, c, k].round(3) - ref[v].values).max()) for k, v in enumerate(VARS)}
print("C17b reproduction from the saved runs, max |diff| vs C17b.csv:", err, flush=True)
assert max(err.values()) < 0.0011, err

keep = ("ctx", "targets", "rows", "es_rows", "es_days", "rounds", "lr", "leaves", "min_leaf", "threads", "seed")
manifest["c17b"] = {
    "submission": "C17b", "public_lb": 0.51159, "c17b_csv_sha256": c17["sha256_csv"],
    "recipe": ("ens20 = equal mean of the 20 members (not clipped); zoo5 = equal mean of the hour-local ridges "
               "HLc5, HLd_tau30, HLg_lag6, GLtau30, HLf_lag0 (RH clipped); LGBr = FBn3_full + LightGBM residual "
               "(RH clipped); scored hours: per-variable weights on [ens20, zoo5, LGBr] (RH clipped); at 00 UTC "
               "final = alpha_v * h00 + (1 - alpha_v) * blend; then RH clipped to [0, 100] "
               "(train/exp/t41/t41_build.py, t22d_build.assemble)"),
    "order": ["ens20", "zoo5", "LGBr", "h00"],
    "coef": coef.tolist(),
    "weights": {v: dict(zip(["ens20", "zoo5", "LGBr"], np.round(W[k], 4).tolist())) for k, v in enumerate(VARS)},
    "alpha00": dict(zip(VARS, alpha.tolist())),
    "h00": manifest["c15a"]["h00"], "fbn3": manifest["c15a"]["fbn3"],
    "zoo5": {"script": "train/exp/t41/zoo5_full.py (zoo5) + train/exp/t29/zoo.py (members)", "members": Z5,
             "fit": "all training hours, deterministic refit"},
    "lgbr": {"script": "train/exp/t22b/t22b_lgb.py", "files": files,
             "bytes": {f: os.path.getsize(os.path.join(MODELS, f)) for f in files},
             "source_kernel": "rodrigopiantoanton/bh-t22b-full",
             "train_args": {k: (lj["args"][k] if k != "targets" else "ridge") for k in keep},
             "best_iter": {v: lj["info"][v]["best_iter"] for v in VARS}, "lightgbm": "4.6.0",
             "features": len(lj["features"]),
             "oof": {"script": "train/exp/t23/ridge_oof.py", "k": 5,
                     "test_rows": "the ridge fitted on all training hours = FBn3_full's test prediction"}},
}
json.dump(manifest, open(os.path.join(MODELS, "manifest.json"), "w"), indent=1)
print("manifest.json updated:", json.dumps(manifest["c17b"])[:800])
