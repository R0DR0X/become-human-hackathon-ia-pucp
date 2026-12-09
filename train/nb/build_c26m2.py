"""Add the C26m2 recipe to models/manifest.json (entry "c26m2"): C26 (entry "c26") plus the C19m period-mean shift
without its 00 UTC RH part (lambda RH -0.2534 at 03..21 UTC and 0 at 00 UTC, V +0.1102 at all scored hours, T and U
0, on D_v = test-period mean of ZOOA1 - SLOT per scored hour x pixel from the C19 members), as
train/exp/t83/t83_build.py built it on the private Kaggle CPU kernel rodrigopiantoanton/bh-t83-build (v2).

The two lambdas were fitted on the public leaderboard (the 8 T63 probes and vertex.py, L110); C26 is the clean
version.  Everything here is read from the T83 build outputs fetched into the repository
(train/exp/t83/out/bh-t83-build/out/: t83_build.json, C26m2.zip is the reference the notebook compares against) and
from the "c20dm" entry (the T63 D statistics, same D).  Nothing is computed beyond sha256.

  .venv/bin/python train/nb/build_c26m2.py           # run from the repository root, < 1 s, reads JSON only

Refuses to overwrite an existing "c26m2" entry.
"""
import hashlib, json, os, sys, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import bh_repro as R

T83 = os.path.join("train", "exp", "t83", "out", "bh-t83-build", "out")
LAM_PUB = {"RH": -0.2534, "T": 0.0, "U": 0.0, "V": 0.1102}      # C19m (L110), t83_build.LAM_PUB
LAM = {"RH_00": 0.0, "RH_03_21": -0.2534, "T": 0.0, "U": 0.0, "V": 0.1102}

MODELS = os.path.join(ROOT, "models")
manifest = R.load_manifest(MODELS)
assert "c26m2" not in manifest, "models/manifest.json already has a c26m2 entry"
assert "c26" in manifest and "c20dm" in manifest, "C26m2 is built on the c26 entry"
rep = json.load(open(os.path.join(ROOT, T83, "t83_build.json")))
assert rep["lam_public"] == LAM_PUB == manifest["c20dm"]["lam"], rep["lam_public"]
assert rep["C20dm_rebuild"]["equals_zip_csv"] and rep["C20dm_rebuild"]["csv_sha256"] == manifest["c20dm"]["c20dm_csv_sha256"], \
    "T83 did not rebuild the manifest's C20dm (same D)"
assert rep["zips"]["C26"]["sha256_csv"] == manifest["c26"]["c26_csv_sha256"], "T83 C26 differs from the manifest"
z = rep["zips"]["C26m2"]
assert z["sanity_pass"] and all(v for k, v in z["checks"].items() if k != "n_rows"), z["checks"]
assert z["vs_C26"]["RH"]["mean_abs_00"] == 0.0 and z["vs_C26"]["T"]["max_abs"] == 0.0 and z["vs_C26"]["U"]["max_abs"] == 0.0
zp = os.path.join(ROOT, T83, "C26m2.zip")
assert R.sha256(zp) == z["sha256_zip"], "C26m2.zip differs from t83_build.json"
with zipfile.ZipFile(zp) as f:
    assert f.namelist() == ["C26m2.csv"], f.namelist()
    assert hashlib.sha256(f.read("C26m2.csv")).hexdigest() == z["sha256_csv"], "C26m2.csv differs from t83_build.json"

manifest["c26m2"] = {
    "submission": "C26m2", "public_lb": 0.51532,
    "c26m2_csv_sha256": z["sha256_csv"], "c26m2_zip_sha256": z["sha256_zip"],
    "recipe": ("C26 (entry c26) + sum_v lam_v D_v, rounded to 3 decimals, RH clipped to [0, 100] afterwards; lam RH "
               "-0.2534 at 03..21 UTC and 0 at 00 UTC, T 0, U 0, V +0.1102 at all scored hours; D_v = mean over the "
               "33 test days of (ZOOA1 - SLOT) per scored hour x pixel for variable v, from the C19 members (ZOOA1 = "
               "zoo5 a1, SLOT = 0.5 ens20 + 0.5 Da), broadcast over the test days (the C20dm D); applied to the C26 "
               "submission as written (train/exp/t83/t83_build.py 'shifted' with per-row lambdas)"),
    "lam_fitted_on_public_leaderboard": True,
    "lam_source": ("vertex of the 8 T63 public-leaderboard probes P_v+- = C19 +- 0.3 D_v (train/exp/t63/vertex.py, "
                   "L110): RH -0.2534, T +0.0044, U -0.0616, V +0.1102; only RH and V kept, and the 00 UTC RH part "
                   "dropped because the C26 00 UTC RH rebuild already removes the zoo there (T83, L139; parent "
                   "decision, L141). C26 is the clean version (no constant fitted on the public leaderboard)"),
    "lam": LAM,
    "base_recipe": "c26",
    "build_script": "train/exp/t83/t83_build.py --cands C26,C26m,C26m2 --alpha-rh 0.7049391116252829",
    "build_kernel": "rodrigopiantoanton/bh-t83-build",
    "reference": "train/exp/t83/out/bh-t83-build/out/C26m2.zip",
    "D": {"members": "ZOOA1 - SLOT of C19", "hours": [0, 3, 6, 9, 12, 15, 18, 21], "n_test_days": 33,
          "stats_t63": manifest["c20dm"]["D"]["stats_t63"], "stats_source": manifest["c20dm"]["D"]["stats_source"],
          "stats_t83": rep["D_stats"],
          "stats_t83_source": "train/exp/t83/out/bh-t83-build/out/t83_build.json ('D_stats')"},
    "RH_clip": z["RH_clip"],
    "code": {"inference": ("train/nb/c20dm_repro.py (period_mean_d, d_rows) and train/nb/c26_repro.py (row_hours, "
                           "lam_rows_c26m2, shifted: the per-row-lambda `shifted` of t83_build.py)")},
    "test_means": z["means"],
    "vs_C26": {v: {k: z["vs_C26"][v][k] for k in ("max_abs", "mean_abs", "mean_abs_00", "mean_abs_03_21")}
               for v in ("RH", "T", "U", "V")},
}
json.dump(manifest, open(os.path.join(MODELS, "manifest.json"), "w"), indent=1)
print("manifest.json updated:", json.dumps(manifest["c26m2"])[:1200])
