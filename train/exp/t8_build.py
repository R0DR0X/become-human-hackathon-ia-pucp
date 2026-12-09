"""T8: write a candidate submission = EQUAL-weight mean of full-data test predictions, optionally followed by the
00 UTC per-pixel linear wind map (fitted on ALL training 00 UTC hours, never on the leaderboard), then check the
CSV against data/sample_submission.csv.  Refuses to overwrite an existing file.

  python train/exp/t8_build.py --models F64_s0 ... --windfix 0.5 --out train/exp/out/cands/C1.csv
"""
import argparse, hashlib, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import pandas as pd
from common import load, find, gfs_to_wrf, write_submission
from t8_eval import wind_map, apply_fix

p = argparse.ArgumentParser()
p.add_argument("--models", nargs="+", required=True)
p.add_argument("--windfix", type=float, default=0.0, help="alpha of the 00 UTC linear wind map (0 = off)")
p.add_argument("--out", required=True)
a = p.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists; write a new name"
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
for n in a.models:
    split = json.load(open(f"{D}/{n}.json"))["args"]["split"]
    assert split == "full", f"{n} was trained with split={split}"
P = None
for n in a.models:
    x = np.load(f"{D}/{n}_test.npy").astype(np.float32)
    P = x if P is None else P + x
P /= len(a.models)
d = load()
if a.windfix:
    fit = np.ones(len(d["ttr"]), bool)                       # all training hours (00 UTC selected inside)
    lin = wind_map(gfs_to_wrf(d["Xtr"], d), d["ttr"], d["Ytr"], fit, (0,))(gfs_to_wrf(d["Xte"], d), d["tte"])
    P = apply_fix(P, d["tte"], lin, a.windfix)
P[..., 0] = np.clip(P[..., 0], 0, 100)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
sub = write_submission(P, d["tte"], a.out)

# format checks against the sample submission
s = pd.read_csv(find("sample_submission.csv"))
c = pd.read_csv(a.out)
checks = {
    "columns": list(c.columns) == list(s.columns),
    "rows": len(c) == len(s),
    "ids": bool((c["id"].values == s["id"].values).all()),
    "no_nan": not c.isna().any().any(),
}
sha = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
json.dump({"models": a.models, "windfix_alpha": a.windfix, "checks": checks, "sha256": sha,
           "means": dict(zip(["RH", "T", "U", "V"], P.mean((0, 1, 2)).round(3).tolist()))},
          open(a.out.replace(".csv", ".json"), "w"), indent=1)
print(a.out, len(a.models), "models", checks, sha, P.mean((0, 1, 2)).round(3))
assert all(checks.values())
