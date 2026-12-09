"""Build models/ for the C1 reproduction: fp16 weights of the 20 ens20 members, the normalization statistics
per GFS base, the 00 UTC wind-fix coefficients and manifest.json (args, seeds, sha256 of every file).

  .venv/bin/python train/nb/build_models.py            # run from the repository root

Sources: train/exp/out/cands/C1.json (member list, alpha) and train/exp/out/<name>.json / <name>.pt.
Refuses to overwrite an existing models/manifest.json.
"""
import datetime, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
import bh_repro as R

R.setup_paths(ROOT)
os.chdir(ROOT)
import torch
from common import load

EXP = os.path.join(ROOT, "train", "exp", "out")
MODELS = os.path.join(ROOT, "models")
assert not os.path.exists(os.path.join(MODELS, "manifest.json")), "models/manifest.json exists"
os.makedirs(MODELS, exist_ok=True)
c1 = json.load(open(os.path.join(EXP, "cands", "C1.json")))

members = []
for name in c1["models"]:
    r = json.load(open(os.path.join(EXP, f"{name}.json")))
    args = {k: v for k, v in r["args"].items() if k != "out"}
    assert args["split"] == "full" and not args.get("pseudo"), name
    dst = os.path.join(MODELS, f"{name}.pt")
    sha = R.export_fp16(os.path.join(EXP, f"{name}.pt"), dst)
    members.append({"name": name, "seed": args["seed"], "variant": R.variant(args), "file": f"{name}.pt",
                    "sha256": sha, "bytes": os.path.getsize(dst), "params": r["params"],
                    "minutes_t4": round(r["minutes"], 2), "args": args})
    print(name, members[-1]["bytes"] // 1024, "KB", sha[:12], flush=True)

# normalization statistics, recomputed by unet.py's own setup code (one member per GFS base)
norm = {}
for v in sorted({m["variant"] for m in members}):
    m = next(m for m in members if m["variant"] == v)
    g = R.build_pipeline(ROOT, m["args"], MODELS)
    for k, x in R.norm_stats(g).items():
        norm[f"{v}/{k}"] = x
    g.clear(); del g
np.savez(os.path.join(MODELS, "norm_stats.npz"), **norm)

# 00 UTC wind fix coefficients (t8_eval.wind_map fitted on all training 00 UTC hours, as t8_build.py for C1)
d = load()
W = np.asarray(R.windfix_weights(R.fit_windfix(d)))
np.save(os.path.join(MODELS, "windfix00.npy"), W)

manifest = {
    "submission": "C1", "public_lb": 0.49650,
    "recipe": "equal-weight mean of the members' test predictions, then at 00 UTC U,V = (1-alpha)*ensemble + alpha*linear map",
    "windfix_alpha": c1["windfix_alpha"], "c1_csv_sha256": c1["sha256"],
    "weights_dtype": "float16", "created": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
    "torch": torch.__version__,
    "files": {"norm_stats.npz": R.sha256(os.path.join(MODELS, "norm_stats.npz")),
              "windfix00.npy": R.sha256(os.path.join(MODELS, "windfix00.npy"))},
    "windfix_shape": list(W.shape),
    "members": members,
}
json.dump(manifest, open(os.path.join(MODELS, "manifest.json"), "w"), indent=1)
print("members", len(members), "total MB", round(sum(m["bytes"] for m in members) / 2**20, 1), "W", W.shape)
