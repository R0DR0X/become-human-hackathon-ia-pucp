"""T22b: build candidate C13b = (1 - w_r - w_x) * ens20 + w_r * FBn3_full + w_x * LGBr_full, then the 00 UTC wind fix
(alpha 0.5, t8_eval.wind_map fitted on all training 00 UTC hours), RH clipped 0..100.  Same pipeline as
train/exp/fam2/fam_c11.py build --pca 0 (C11b = the same with w_x = 0), with two reproduction checks first:
the ens20 + fix part must reproduce C1.csv and the blend at w_x = 0 must reproduce C11b.csv (3-decimal rounding).
Writes <out>.csv, <out>.json (recipe, checks, sha256), <out>.zip (the CSV, deflated), <out>.txt (sha256 of csv and
zip + one-line description).  Refuses to overwrite.

  python train/exp/t22b/t22b_build.py --member LGBr --wr 0.20 --wx 0.10 --out train/exp/out/cands/C13b.csv
"""
import argparse, hashlib, json, os, sys, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "fam2"))
import numpy as np
import pandas as pd
from common import load, gfs_to_wrf, find, write_submission, VARS
from t8_eval import wind_map, apply_fix
from t12_pca import C1_MODELS
from fam_c11 import blend

D = os.path.join(HERE, "..", "out")
p = argparse.ArgumentParser()
p.add_argument("--member", default="LGBr")
p.add_argument("--wr", type=float, default=0.20)
p.add_argument("--wx", type=float, default=0.10)
p.add_argument("--desc", default="")
p.add_argument("--analog", default="", help="JSON string of the validation evidence recorded in the sidecar")
p.add_argument("--out", required=True)
a = p.parse_args()
base = a.out[:-4]
for ext in (".csv", ".json", ".zip", ".txt"):
    assert not os.path.exists(base + ext), f"{base + ext} exists; write a new name"

d = load()
ens = None
for n in C1_MODELS:
    assert json.load(open(f"{D}/{n}.json"))["args"]["split"] == "full", n
    x = np.load(f"{D}/{n}_test.npy").astype(np.float32)
    ens = x if ens is None else ens + x
ens /= len(C1_MODELS)
assert json.load(open(f"{D}/fam2/FBn3_full.json"))["args"]["split"] == "full"
rid = np.load(f"{D}/fam2/FBn3_full_test.npy").astype(np.float32)
rid[..., 0] = np.clip(rid[..., 0], 0, 100)
mj = json.load(open(f"{D}/t22b/{a.member}_full.json"))
assert mj["ctx"] == "full", mj["ctx"]
lg = np.load(f"{D}/t22b/{a.member}_full_test.npy").astype(np.float32)
lg[..., 0] = np.clip(lg[..., 0], 0, 100)
assert ens.shape == rid.shape == lg.shape == (len(d["tte"]), 70, 35, 4)

Xg, Xte = gfs_to_wrf(d["Xtr"], d), gfs_to_wrf(d["Xte"], d)
lin = wind_map(Xg, d["ttr"], d["Ytr"], np.ones(len(d["ttr"]), bool), (0,))(Xte, d["tte"])
sample = pd.read_csv(find("sample_submission.csv"))
pos = {k: i for i, k in enumerate(d["tte"])}
parts = sample["id"].str.split("_", expand=True)
ti, rr, cc_ = parts[0].map(pos).values, parts[1].astype(int).values, parts[2].astype(int).values


def final(W):
    P = apply_fix(blend([ens, rid, lg], np.repeat(np.array([W], np.float64), 4, 0)), d["tte"], lin, 0.5)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def maxdiff(P, csv):
    ref = pd.read_csv(csv)
    return {v: float(np.abs(P[ti, rr, cc_, k].round(3) - ref[v].values).max()) for k, v in enumerate(VARS)}


repro = {"C1": maxdiff(final([1, 0, 0]), f"{D}/cands/C1.csv"),
         "C11b": maxdiff(final([0.8, 0.2, 0]), f"{D}/cands/C11b.csv")}
print("reproduction max |diff|:", repro, flush=True)
assert all(max(r.values()) < 0.0011 for r in repro.values()), repro
W = [1 - a.wr - a.wx, a.wr, a.wx]
Q = final(W)
write_submission(Q, d["tte"], base + ".csv")
cc = pd.read_csv(base + ".csv")
checks = {"columns": list(cc.columns) == list(sample.columns), "rows": len(cc) == len(sample) == 646800,
          "ids": bool((cc["id"].values == sample["id"].values).all()), "no_nan": not cc.isna().any().any()}
c11b = pd.read_csv(f"{D}/cands/C11b.csv")
diff = {v: {"max": round(float(np.abs(cc[v].values - c11b[v].values).max()), 4),
            "mean": round(float(np.abs(cc[v].values - c11b[v].values).mean()), 4)} for v in VARS}
assert all(checks.values()), checks
with zipfile.ZipFile(base + ".zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.write(base + ".csv", os.path.basename(base) + ".csv")
sha = hashlib.sha256(open(base + ".csv", "rb").read()).hexdigest()
shaz = hashlib.sha256(open(base + ".zip", "rb").read()).hexdigest()
recipe = (f"blend ens20 {W[0]:.2f} + FBn3_full {W[1]:.2f} + {a.member}_full {W[2]:.2f} (shared by RH, T, U, V)"
          " -> 00 UTC wind fix alpha 0.5 (all training 00 UTC hours) -> RH clip; no PCA")
json.dump({"recipe": recipe, "members": {"ens": C1_MODELS, "ridge": "fam2/FBn3_full", "lgb": f"t22b/{a.member}_full"},
           "weights_ens_ridge_lgb": W, "reproduction_maxdiff": repro, "checks": checks, "sha256_csv": sha,
           "sha256_zip": shaz, "abs_diff_vs_C11b": diff, "validation_analog": json.loads(a.analog) if a.analog else None,
           "means": dict(zip(VARS, Q.mean((0, 1, 2)).round(3).tolist()))}, open(base + ".json", "w"), indent=1)
open(base + ".txt", "w").write(f"{os.path.basename(base)}.csv sha256 {sha}\n{os.path.basename(base)}.zip sha256 {shaz}\n"
                               f"{a.desc or recipe}\n")
print(base, checks, "csv", sha, "zip", shaz, "\n|cand-C11b|:", diff)
