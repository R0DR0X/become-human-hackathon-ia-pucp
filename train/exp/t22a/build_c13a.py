"""T22a: build candidate C13a with the fam_c11.py pipeline (same checks, C1 reproduction, CSV writer), the FBn3
member replaced by the AnEnR member (bag.py: FBn3_full + analog mean of the out-of-fold FBn3 residual over all
training hours) at the C11b weight 0.20, then the 00 UTC wind fix (alpha 0.5, all training 00 UTC hours); no PCA.
Then zip the CSV and write sha256 + a one-line description (C13a.txt).

  python train/exp/t22a/build_c13a.py
"""
import hashlib, json, os, sys, types, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "fam2"))
import numpy as np
import fam_c11

OUT = os.path.join(HERE, "..", "out", "t22a")
CAND = os.path.join(HERE, "..", "out", "cands", "C13a.csv")

meta = f"{OUT}/AnEnR_full.json"
if not os.path.exists(meta):
    json.dump({"name": "AnEnR_full", "family": "T22a analog-ensemble residual correction of FBn3 (bag of 72 settings)",
               "args": {"split": "full", "pool": "all training hours", "base": "FBn3oof_full (test rows = FBn3_full)",
                        "settings": "tiles 1x1/5x5/10x5 x lags 0/-1..1 x vw eq/own4 x window 0/1 x K 10/20/40"}},
              open(meta, "w"), indent=1)
fam_c11.OUT = OUT                                   # member files: out/t22a/AnEnR_full_test.npy + AnEnR_full.json
W = np.array([[0.8, 0.2]] * 4)
analog = {"protocol": "FBn3 replaced by AnEnR at fixed w 0.20 (no fitted weight), 00 UTC fix inside",
          "V1": "0.48296 vs C11b@0.20 0.48029 (+0.00267)", "VM_fwd_pool": "0.42981 vs 0.42682 (+0.00298)",
          "strict_T21_xfit_single_weight": "V1 -0.00325 (w 0.63 from VM), VM +0.00719 (w 0.31 from V1): no pass"}
a = types.SimpleNamespace(members=["AnEnR"], pca=0, out=CAND, analog=json.dumps(analog))
fam_c11.build(a, W)

zp = CAND.replace(".csv", ".zip")
assert not os.path.exists(zp), zp
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(CAND, "C13a.csv")
sha_csv = hashlib.sha256(open(CAND, "rb").read()).hexdigest()
sha_zip = hashlib.sha256(open(zp, "rb").read()).hexdigest()
with open(CAND.replace(".csv", ".txt"), "w") as f:
    f.write(f"C13a: 0.8 ens20 + 0.2 AnEnR (FBn3_full + analog-ensemble mean of out-of-fold FBn3 residuals, bag of 72 "
            f"settings, pool = all training hours) -> 00 UTC wind fix 0.5; no PCA. Validation at fixed w 0.20 vs C11b analog: "
            f"V1 +0.00267, VM(fwd pool) +0.00298; strict T21 cross-fitted weight: V1 -0.00325 / VM +0.00719 (no pass). "
            f"sha256(csv) {sha_csv} sha256(zip) {sha_zip}\n")
print(zp, sha_zip, "csv", sha_csv)
