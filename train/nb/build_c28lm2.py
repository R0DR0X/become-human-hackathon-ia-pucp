"""Add the C28lm2 recipe to models/manifest.json (entry "c28lm2"): C28l (entry "c28l") plus the C26m2 period-mean
shift (lambda RH -0.2534 at 03..21 UTC and 0 at 00 UTC, V +0.1102 at all scored hours, T and U 0, on D_v = test-period
mean of ZOOA1 - SLOT per scored hour x pixel from the C19 members: the C26m2 D), as train/exp/t90/t90_build.py
--items L1:item built it on the private Kaggle CPU kernel rodrigopiantoanton/bh-t90-build (T90 amendment A1).

The two lambdas were fitted on the public leaderboard (the 8 T63 probes and vertex.py, L110; the 00 UTC RH part
dropped as in C26m2, L141); C28l is the clean version.  Everything here is read from the T90 build outputs fetched
into the repository (train/exp/t90/out/bh-t90-build/out/: t90_build.json, C28lm2.zip is the reference the notebook
compares against) and from the "c26m2" entry (same lambdas, same D).  Nothing is computed beyond sha256.

  .venv/bin/python train/nb/build_c28lm2.py          # run from the repository root, < 1 s, reads JSON only

Refuses to overwrite an existing "c28lm2" entry.
"""
import hashlib, json, os, sys, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import bh_repro as R

T90B = os.path.join("train", "exp", "t90", "out", "bh-t90-build", "out")
LAM_PUB = {"RH": -0.2534, "T": 0.0, "U": 0.0, "V": 0.1102}      # C19m (L110), t90_build.LAM_PUB

MODELS = os.path.join(ROOT, "models")
manifest = R.load_manifest(MODELS)
assert "c28lm2" not in manifest, "models/manifest.json already has a c28lm2 entry"
assert "c28l" in manifest and "c26m2" in manifest, "C28lm2 is built on the c28l entry"
c26m2 = manifest["c26m2"]
rep = json.load(open(os.path.join(ROOT, T90B, "t90_build.json")))
assert rep["lam_public"] == LAM_PUB == manifest["c20dm"]["lam"], rep["lam_public"]
assert rep["C26m2_rebuild"]["csv_sha256"] == c26m2["c26m2_csv_sha256"], "T90 did not rebuild the manifest's C26m2 (same D)"
assert rep["zips"]["C28l"]["sha256_csv"] == manifest["c28l"]["c28l_csv_sha256"], "T90 C28l differs from the manifest"
z = rep["zips"]["C28lm2"]
assert z["sanity_pass"] and all(v for k, v in z["checks"].items() if k != "n_rows"), z["checks"]
zp = os.path.join(ROOT, T90B, "C28lm2.zip")
assert R.sha256(zp) == z["sha256_zip"], "C28lm2.zip differs from t90_build.json"
with zipfile.ZipFile(zp) as f:
    assert f.namelist() == ["C28lm2.csv"], f.namelist()
    assert hashlib.sha256(f.read("C28lm2.csv")).hexdigest() == z["sha256_csv"], "C28lm2.csv differs from t90_build.json"

manifest["c28lm2"] = {
    "submission": "C28lm2", "public_lb": 0.51571,
    "c28lm2_csv_sha256": z["sha256_csv"], "c28lm2_zip_sha256": z["sha256_zip"],
    "recipe": ("C28l (entry c28l) + sum_v lam_v D_v, rounded to 3 decimals, RH clipped to [0, 100] afterwards; lam RH "
               "-0.2534 at 03..21 UTC and 0 at 00 UTC, T 0, U 0, V +0.1102 at all scored hours; D_v = the C26m2 D "
               "(mean over the 33 test days of (ZOOA1 - SLOT) per scored hour x pixel for variable v, from the C19 "
               "members, SLOT = 0.5 ens20 + 0.5 Da, not the L1 slot), applied to the C28l submission as written "
               "(train/exp/t90/t90_build.py 'shifted_m2')"),
    "lam_fitted_on_public_leaderboard": True,
    "lam_source": ("the C26m2 lambdas (entry c26m2): vertex of the 8 T63 public-leaderboard probes P_v+- = C19 +- 0.3 "
                   "D_v (train/exp/t63/vertex.py, L110), RH and V kept, the 00 UTC RH part dropped (L141). C28l is the "
                   "clean version (no constant fitted on the public leaderboard)"),
    "lam": c26m2["lam"],
    "base_recipe": "c28l",
    "build_script": "train/exp/t90/t90_build.py --items L1:item",
    "build_kernel": "rodrigopiantoanton/bh-t90-build",
    "reference": "train/exp/t90/out/bh-t90-build/out/C28lm2.zip",
    "D": c26m2["D"],
    "RH_clip": z["RH_clip"],
    "code": {"inference": ("train/nb/c20dm_repro.py (period_mean_d, d_rows) and train/nb/c26_repro.py (row_hours, "
                           "lam_rows_c26m2, shifted), as C26m2, on the C28l submission")},
    "test_means": z["means"],
    "vs_C26m2": {v: {k: z["vs_C26m2"][v][k] for k in ("max_abs", "mean_abs", "mean_abs_00", "mean_abs_03_21")}
                 for v in ("RH", "T", "U", "V")},
}
json.dump(manifest, open(os.path.join(MODELS, "manifest.json"), "w"), indent=1)
print("manifest.json updated:", json.dumps(manifest["c28lm2"])[:1200])
