"""Add the C29um2 recipe to models/manifest.json (entry "c29um2"): C29u (entry "c29u") plus the C26m2 period-mean
shift (lambda RH -0.2534 at 03..21 UTC and 0 at 00 UTC, V +0.1102 at all scored hours, T and U 0, on D_v = test-period
mean of ZOOA1 - SLOT per scored hour x pixel from the C19 members: the C26m2 D), as train/exp/t92/t92_build.py --uv item
built it on the private Kaggle CPU kernel rodrigopiantoanton/bh-t92-build (step 4).

The two lambdas were fitted on the public leaderboard (the 8 T63 probes and vertex.py, L110; the 00 UTC RH part
dropped as in C26m2, L141); C29u is the clean version.  Everything here is read from the T92 build outputs fetched
into the repository (train/exp/t92/out/bh-t92-build/out/: t92_build.json, C29um2.zip is the reference the notebook
compares against) and from the "c28lm2" entry (same lambdas, same D).  Nothing is computed beyond sha256.

  .venv/bin/python train/nb/build_c29um2.py          # run from the repository root, < 1 s, reads JSON only

Refuses to overwrite an existing "c29um2" entry.
"""
import hashlib, json, os, sys, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import bh_repro as R

T92B = os.path.join("train", "exp", "t92", "out", "bh-t92-build", "out")
LAM_PUB = {"RH": -0.2534, "T": 0.0, "U": 0.0, "V": 0.1102}      # C19m (L110), t92_build.LAM_PUB

MODELS = os.path.join(ROOT, "models")
manifest = R.load_manifest(MODELS)
assert "c29um2" not in manifest, "models/manifest.json already has a c29um2 entry"
assert "c29u" in manifest and "c28lm2" in manifest, "C29um2 is built on the c29u entry"
c28lm2 = manifest["c28lm2"]
rep = json.load(open(os.path.join(ROOT, T92B, "t92_build.json")))
assert rep["lam_public"] == LAM_PUB == manifest["c20dm"]["lam"], rep["lam_public"]
assert rep["C28lm2_rebuild"]["csv_sha256"] == c28lm2["c28lm2_csv_sha256"], "T92 did not rebuild the manifest's C28lm2 (same D)"
assert rep["zips"]["C29u"]["sha256_csv"] == manifest["c29u"]["c29u_csv_sha256"], "T92 C29u differs from the manifest"
z = rep["zips"]["C29um2"]
assert z["sanity_pass"] and all(v for k, v in z["checks"].items() if k != "n_rows"), z["checks"]
zp = os.path.join(ROOT, T92B, "C29um2.zip")
assert R.sha256(zp) == z["sha256_zip"], "C29um2.zip differs from t92_build.json"
with zipfile.ZipFile(zp) as f:
    assert f.namelist() == ["C29um2.csv"], f.namelist()
    assert hashlib.sha256(f.read("C29um2.csv")).hexdigest() == z["sha256_csv"], "C29um2.csv differs from t92_build.json"

manifest["c29um2"] = {
    "submission": "C29um2", "public_lb": 0.51575,
    "c29um2_csv_sha256": z["sha256_csv"], "c29um2_zip_sha256": z["sha256_zip"],
    "recipe": ("C29u (entry c29u) + sum_v lam_v D_v, rounded to 3 decimals, RH clipped to [0, 100] afterwards; lam RH "
               "-0.2534 at 03..21 UTC and 0 at 00 UTC, T 0, U 0, V +0.1102 at all scored hours; D_v = the C26m2 D "
               "(mean over the 33 test days of (ZOOA1 - SLOT) per scored hour x pixel for variable v, from the C19 "
               "members, SLOT = 0.5 ens20 + 0.5 Da, neither the L1 nor the UL slot), applied to the C29u submission as "
               "written (train/exp/t92/t92_build.py 'shifted_m2')"),
    "lam_fitted_on_public_leaderboard": True,
    "lam_source": ("the C26m2 / C28lm2 lambdas (entry c28lm2): vertex of the 8 T63 public-leaderboard probes P_v+- = "
                   "C19 +- 0.3 D_v (train/exp/t63/vertex.py, L110), RH and V kept, the 00 UTC RH part dropped (L141). "
                   "C29u is the clean version (no constant fitted on the public leaderboard)"),
    "lam": c28lm2["lam"],
    "base_recipe": "c29u",
    "build_script": "train/exp/t92/t92_build.py --uv item",
    "build_kernel": "rodrigopiantoanton/bh-t92-build",
    "reference": "train/exp/t92/out/bh-t92-build/out/C29um2.zip",
    "D": c28lm2["D"],
    "RH_clip": z["RH_clip"],
    "code": {"inference": ("train/nb/c20dm_repro.py (period_mean_d, d_rows) and train/nb/c26_repro.py (row_hours, "
                           "lam_rows_c26m2, shifted), as C28lm2, on the C29u submission")},
    "test_means": z["means"],
    "vs_C28lm2": {v: {k: z["vs_C28lm2"][v][k] for k in ("max_abs", "mean_abs", "mean_abs_00", "mean_abs_03_21")}
                  for v in ("RH", "T", "U", "V")},
}
json.dump(manifest, open(os.path.join(MODELS, "manifest.json"), "w"), indent=1)
print("manifest.json updated:", json.dumps(manifest["c29um2"])[:1200])
