"""Add the C15a recipe to models/: h00_full.npz (the 00 UTC cold-start model of C13h / C14b / C15a, fitted on all
training 00 UTC frames by train/exp/t25/h00.py, 3 MB) and the "c15a" entry of models/manifest.json (blend weights,
00 UTC alphas, FBn3_full's fam_b.py args, the zoo members, sha256 of C15a.csv) plus files["h00_full.npz"].

Why ship h00_full.npz: it is small, and it pins the exact model behind the submission. The notebook still refits it
from the official data and reports the difference. The 7 zoo ridges (424 MB of coefficients) and FBn3_full are refit
by the notebook instead (deterministic, ~12 + ~16 min on CPU).

  .venv/bin/python train/nb/build_c15a.py            # run from the repository root

Checks: the refit 00 UTC model equals train/exp/out/t25/h00_full.npz; assembling C15a with bh_repro.assemble from the
saved runs (20 member test predictions, FBn3_full_test.npy, zoo8_full_test.npy) reproduces train/exp/out/cands/C15a.csv
to its 3-decimal rounding. Refuses to overwrite models/h00_full.npz.
"""
import json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
import bh_repro as R

R.setup_paths(ROOT)
os.chdir(ROOT)
from common import load, find, VARS
import h00 as H
import zoo as Z

EXP = os.path.join(ROOT, "train", "exp", "out")
MODELS = os.path.join(ROOT, "models")
FILE = "h00_full.npz"
dst = os.path.join(MODELS, FILE)
assert not os.path.exists(dst), f"{dst} exists"
c15 = json.load(open(os.path.join(EXP, "cands", "C15a.json")))
manifest = R.load_manifest(MODELS)
assert [m["name"] for m in manifest["members"]] == c15["members"]["ens"], "member list differs from C15a.json"
coef = np.load(os.path.join(EXP, "t29", "t29_eval_coef.npz"))[c15["coef_key"]]      # (8, 4, 7)
alpha = coef[0, :, 6].tolist()
w = coef[1, 0, :5]
assert np.allclose(coef[1:], coef[1:2]) and np.allclose(w, [0.6, 0, 0.4, 0, 0]), w
fb = json.load(open(os.path.join(EXP, "fam2", "FBn3_full.json")))
fb_args = {k: v for k, v in fb["args"].items() if k != "out"}

d = load()
src = os.path.join(EXP, "t25", FILE)
diff = R.h00_agreement(R.fit_h00(d), H.load_h00(src))
print("00 UTC model refit vs", src, "max |diff|", diff, flush=True)
assert diff < 1e-9, diff
shutil.copyfile(src, dst)

# C15a check from the saved runs (the same inputs t29_build.py used)
ens = None
for n in c15["members"]["ens"]:
    x = np.load(os.path.join(EXP, f"{n}_test.npy")).astype(np.float32)
    ens = x if ens is None else ens + x
ens /= len(c15["members"]["ens"])
zoo8 = np.load(os.path.join(EXP, "t29", "zoo8_full_test.npy")).astype(np.float32)
zoo8[..., 0] = np.clip(zoo8[..., 0], 0, 100)
Q = R.assemble([ens, zoo8], [0.6, 0.4], R.predict_h00(H.load_h00(dst), d), d["tte"], alpha)
ref = pd.read_csv(os.path.join(EXP, "cands", "C15a.csv"))
sample = pd.read_csv(find("sample_submission.csv"))
pos = {k: i for i, k in enumerate(d["tte"])}
parts = sample["id"].str.split("_", expand=True)
ti, r, c = parts[0].map(pos).values, parts[1].astype(int).values, parts[2].astype(int).values
err = {v: float(np.abs(Q[ti, r, c, k].round(3) - ref[v].values).max()) for k, v in enumerate(VARS)}
print("C15a reproduction from the saved runs, max |diff| vs C15a.csv:", err, flush=True)
assert max(err.values()) < 0.0011, err

manifest["files"][FILE] = R.sha256(dst)
manifest["c15a"] = {
    "submission": "C15a", "public_lb": 0.51077, "c15a_csv_sha256": c15["sha256_csv"],
    "recipe": ("ens20 = equal mean of the 20 members (not clipped); zoo8 = equal mean of FBn3_full and the 7 hour-local "
               "ridges, RH clipped; scored hours: 0.60 ens20 + 0.40 zoo8 (RH clipped); at 00 UTC final = alpha_v * h00 + "
               "(1 - alpha_v) * blend; then RH clipped to [0, 100] (train/exp/t29/t29_build.py, t22d_build.assemble)"),
    "weights": {"ens20": 0.6, "zoo8": 0.4},
    "alpha00": dict(zip(VARS, alpha)),
    "h00": {"file": FILE, "script": "train/exp/t25/h00.py", "lam": 0.01, "rh_phys": False,
            "fit": f"all {int(H.load_h00(dst)['n_fit'])} training 00 UTC frames",
            "inputs": "4 interpolated GFS variables + same-variable raw 3x3 GFS cells, lag 0; per-pixel ridge"},
    "fbn3": {"script": "train/exp/fam2/fam_b.py", "args": fb_args, "lambda_over_n": fb["lambda_over_n"],
             "minutes_original": round(fb["minutes"], 1)},
    "zoo": {"script": "train/exp/t29/zoo.py", "members": Z.ZOO, "fit": "all training hours, deterministic refit"},
}
json.dump(manifest, open(os.path.join(MODELS, "manifest.json"), "w"), indent=1)
print("manifest.json updated:", json.dumps(manifest["c15a"])[:600])
