"""Add the C26 recipe to models/manifest.json (entry "c26"): C20d (entry "c20d") plus the T83 00 UTC RH rebuild
(h00 rh_phys=True; zoo weight 0 at 00 UTC for RH, moved to the U-Net slot; alpha_RH 0.7049391116252829; the rollout
re-run from the new 00 UTC frame with rh_phys in its inner lambda choice), as train/exp/t83/t83_build.py built it on
the private Kaggle CPU kernel rodrigopiantoanton/bh-t83-build (v2).

Everything here is read from the T83 build outputs fetched into the repository
(train/exp/t83/out/bh-t83-build/out/: t83_build.json, C26.zip is the reference the notebook compares against) and
from the byte copy of t83_lib.py in train/nb/c26/ (sha256 of copy == original).  Nothing is computed beyond sha256.

  .venv/bin/python train/nb/build_c26.py             # run from the repository root, < 1 s, reads JSON only

Refuses to overwrite an existing "c26" entry.
"""
import hashlib, json, os, sys, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import bh_repro as R

T83 = os.path.join("train", "exp", "t83", "out", "bh-t83-build", "out")
COPIES = {"train/nb/c26/t83_lib.py": "train/exp/t83/t83_lib.py"}
ALPHA_RH = 0.7049391116252829                                  # T83 alpha_build (V1 u V2 fit, L139)

MODELS = os.path.join(ROOT, "models")
manifest = R.load_manifest(MODELS)
assert "c26" not in manifest, "models/manifest.json already has a c26 entry"
assert "c20d" in manifest and "c19" in manifest, "C26 is built on the c20d entry"
rep = json.load(open(os.path.join(ROOT, T83, "t83_build.json")))
assert rep["alpha_rh"] == ALPHA_RH, rep["alpha_rh"]
assert rep["C20d_rebuild"]["equals_zip_csv"] and rep["C20d_rebuild"]["csv_sha256"] == manifest["c20d"]["c20d_csv_sha256"], \
    "T83 did not rebuild the manifest's C20d"
assert max(rep["h00"]["refit_vs_stored_H0_max_abs"]) == 0.0 and max(rep["h00"]["phys_vs_stored_H0_max_abs"][1:]) == 0.0, rep["h00"]
assert max(rep["rollout"]["rerun_vs_stored_AR_max_abs"]) == 0.0, rep["rollout"]
coef00 = rep["coef_C26_00UTC_RH"]
assert coef00[1] == 0.0 and coef00[4] == ALPHA_RH and abs(sum(coef00) - 1) < 1e-12, coef00
c19coef = manifest["c19"]["coef"]
assert coef00[2] == c19coef[0][0][2] == 0.0, "LGBr has weight 0 for RH in C19"
z = rep["zips"]["C26"]
assert z["sanity_pass"] and all(v for k, v in z["checks"].items() if k != "n_rows"), z["checks"]
zp = os.path.join(ROOT, T83, "C26.zip")
assert R.sha256(zp) == z["sha256_zip"], "C26.zip differs from t83_build.json"
with zipfile.ZipFile(zp) as f:
    assert f.namelist() == ["C26.csv"], f.namelist()
    assert hashlib.sha256(f.read("C26.csv")).hexdigest() == z["sha256_csv"], "C26.csv differs from t83_build.json"

sha = {}
for copy, orig in COPIES.items():
    a = hashlib.sha256(open(os.path.join(ROOT, copy), "rb").read()).hexdigest()
    b = hashlib.sha256(open(os.path.join(ROOT, orig), "rb").read()).hexdigest()
    assert a == b, f"{copy} is not a byte copy of {orig}"
    sha[copy] = a

manifest["c26"] = {
    "submission": "C26", "public_lb": 0.51469,
    "c26_csv_sha256": z["sha256_csv"], "c26_zip_sha256": z["sha256_zip"],
    "recipe": ("C20d (entry c20d) with the T83 00 UTC RH rebuild (train/exp/t83/PREREG.md item 1): (a) the 00 UTC "
               "model for RH = h00.fit_h00(lam=0.01, rh_phys=True) on all training 00 UTC frames (T/U/V as the c15a "
               "h00 model); (b) at 00 UTC, RH only, the zoo weight of the non-h00 blend set to 0 and moved to the "
               "U-Net slot; (c) alpha_RH = 0.7049391116252829 (least squares on the V1 u V2 00 UTC RH rows), T/U/V "
               "keep the C17b alphas; (d) the T58 rollout member re-run from the rh_phys 00 UTC frame, with rh_phys "
               "also in its inner lambda choice (t83_lib.ar_member83), rollout weights unchanged; then the U/V "
               "distance gate as C19 / C20d (train/exp/t83/t83_build.py)"),
    "base_recipe": "c20d",
    "build_script": "train/exp/t83/t83_build.py --cands C26,C26m,C26m2 --alpha-rh 0.7049391116252829",
    "build_kernel": "rodrigopiantoanton/bh-t83-build",
    "reference": "train/exp/t83/out/bh-t83-build/out/C26.zip",
    "h00_rh": {"rh_phys": True, "lam": 0.01, "fit_rows": "all training 00 UTC frames", "alpha_rh": ALPHA_RH,
               "alpha_source": "T83 alpha_build: pooled least-squares fit on the V1 u V2 00 UTC RH rows (L139)",
               "phys_minus_c15a_h00_RH_mean": rep["h00"]["phys_minus_stored_RH_mean"],
               "phys_vs_c15a_h00_RH_mean_abs": rep["h00"]["phys_vs_stored_RH_mean_abs"]},
    "coef_00UTC_RH": coef00,
    "coef_note": ("C26 coefficients = c19 coef (8 hours x 4 variables x [SLOT, zoo, LGBr, AR, h00]) with the 00 UTC "
                  "RH row replaced by coef_00UTC_RH"),
    "rollout": {"rh_phys_inner": True, "lam": rep["rollout"]["lam"][1], "filled": rep["rollout"]["filled"][1],
                "phys_minus_c19_AR_mean_abs": rep["rollout"]["phys_minus_stored_AR_mean_abs"],
                "code": "t83_lib.ar_member83(fold='full', rh_phys=True) + t58_lib.ar_fields"},
    "code": {"inference": ("train/nb/c26_repro.py (the C26 blocks of t83_build.py main() and its rebuild as "
                           "functions) on train/nb/c20d_repro.py and train/nb/c19_repro.py"),
             "copies": COPIES, "copies_sha256": sha},
    "test_means": z["means"],
    "vs_C20d": {v: {k: z["vs_C20d"][v][k] for k in ("max_abs", "mean_abs", "mean_abs_00", "mean_abs_03_21")}
                for v in ("RH", "T", "U", "V")},
}
json.dump(manifest, open(os.path.join(MODELS, "manifest.json"), "w"), indent=1)
print("manifest.json updated:", json.dumps(manifest["c26"])[:800])
