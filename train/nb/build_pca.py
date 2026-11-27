"""Add the PCA projection of submission C10 to models/: pca_k75.npz (per-pixel centre + top-75 components per
variable of the raw training WRF fields, fitted on ALL training hours by train/exp/t12_pca.py's Proj) and its
entry in models/manifest.json ("pca" + files[...] sha256).

Why ship the basis instead of only recomputing it: the projection depends on a 2450x2450 eigendecomposition, whose
trailing digits vary with the BLAS library; the saved basis makes predict mode reproduce C10 exactly on any machine.
The notebook still recomputes it from the official training data and reports the difference.

  .venv/bin/python train/nb/build_pca.py            # run from the repository root

Checks: rebuilding C1 from the saved fp32 member predictions in train/exp/out/ and projecting it with the saved
basis must reproduce train/exp/out/cands/C10.csv to its 3-decimal rounding. Refuses to overwrite pca_k75.npz.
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
from common import load, gfs_to_wrf, find, VARS

EXP = os.path.join(ROOT, "train", "exp", "out")
MODELS = os.path.join(ROOT, "models")
c10 = json.load(open(os.path.join(EXP, "cands", "C10.json")))
pca = c10["pca"]
assert (pca["space"], pca["center"], pca["vars"]) == ("raw", "pixel", VARS), pca
FILE = R.PCA_FILE.format(k=pca["k"])
dst = os.path.join(MODELS, FILE)
assert not os.path.exists(dst), f"{dst} exists"
manifest = R.load_manifest(MODELS)
assert [m["name"] for m in manifest["members"]] == c10["models"], "member list differs from C10.json"

d = load()
mu, V = R.fit_pca(d, pca["k"])
np.savez(dst, mu=mu, V=V)
print(FILE, "mu", mu.shape, "V", V.shape, os.path.getsize(dst) // 1024, "KB", flush=True)

# C10 check from the saved fp32 runs (the same inputs t12_pca.py build used)
P = None
for n in c10["models"]:
    x = np.load(os.path.join(EXP, f"{n}_test.npy")).astype(np.float32)
    P = x if P is None else P + x
P /= len(c10["models"])
P = R.finish(P, d, R.fit_windfix(d), c10["windfix_alpha"])
Q = R.apply_pca(P, d["tte"], *R.load_pca(dst))
ref = pd.read_csv(os.path.join(EXP, "cands", "C10.csv"))
sample = pd.read_csv(find("sample_submission.csv"))
pos = {k: i for i, k in enumerate(d["tte"])}
parts = sample["id"].str.split("_", expand=True)
ti, r, c = parts[0].map(pos).values, parts[1].astype(int).values, parts[2].astype(int).values
err = {v: float(np.abs(Q[ti, r, c, k].round(3) - ref[v].values).max()) for k, v in enumerate(VARS)}
print("C10 reproduction max |diff| vs C10.csv:", err, flush=True)
assert max(err.values()) < 0.0011, err

manifest["files"][FILE] = R.sha256(dst)
manifest["pca"] = {"file": FILE, "k": pca["k"], "space": "raw", "center": "pixel", "vars": VARS,
                   "fit": f"all {len(d['ttr'])} training WRF hours (train/exp/t12_pca.py Proj)",
                   "submission": "C10", "public_lb": 0.49673, "c10_csv_sha256": c10["sha256"],
                   "recipe": "after the C1 recipe: per variable P_k = mu + (P - mu) V_k V_k^T, then RH clipped to [0, 100]"}
json.dump(manifest, open(os.path.join(MODELS, "manifest.json"), "w"), indent=1)
print("manifest.json updated:", manifest["pca"])
