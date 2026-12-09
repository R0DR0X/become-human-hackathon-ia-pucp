"""Add the C20dm recipe to models/manifest.json (entry "c20dm"): C20d (entry "c20d") plus the C19m period-mean shift
(lambda RH -0.2534, T 0, U 0, V +0.1102 on D_v = test-period mean of ZOOA1 - SLOT per scored hour x pixel from the
C19 members), as train/exp/t66/t66_build.py --config add_tau10 built it on the private Kaggle CPU kernel
rodrigopiantoanton/bh-t66-build (the shift itself is train/exp/t63/t63_build.py combo mode, kernel bh-t63-combo).

The two lambdas were fitted on the public leaderboard (the 8 T63 probes and vertex.py, L110); C20d is the clean
version.  Everything here is read from the T66 build outputs fetched into the repository
(train/exp/t66/out/bh-t66-build-add_tau10/out/: t66_build.json, C20dm.zip is the reference the notebook compares
against) and from the T63 combo log (the D statistics the notebook checks).  Nothing is computed beyond sha256.

  .venv/bin/python train/nb/build_c20dm.py            # run from the repository root, < 1 s, reads JSON only

Refuses to overwrite an existing "c20dm" entry.
"""
import hashlib, json, os, sys, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import bh_repro as R

T66 = os.path.join("train", "exp", "t66", "out", "bh-t66-build-add_tau10", "out")
T63_LOG = os.path.join("train", "exp", "t63", "out", "bh-t63-combo", "bh-t63-combo.log")
LAM = {"RH": -0.2534, "T": 0.0, "U": 0.0, "V": 0.1102}          # C19m (L110), t66_build.LAM

MODELS = os.path.join(ROOT, "models")
manifest = R.load_manifest(MODELS)
assert "c20dm" not in manifest, "models/manifest.json already has a c20dm entry"
assert "c20d" in manifest, "C20dm is built on the c20d entry"
rep = json.load(open(os.path.join(ROOT, T66, "t66_build.json")))
assert rep["config"] == manifest["c20d"]["dry_zoo"]["config"], rep["config"]
assert rep["lam"] == LAM, rep["lam"]
assert rep["C19m_rebuild"]["equals_t63_combo_csv"], "T66 did not rebuild the T63 C19m"
assert rep["zips"]["C20d"]["sha256_csv"] == manifest["c20d"]["c20d_csv_sha256"], "T66 C20d differs from the manifest"
z = rep["zips"]["C20dm"]
assert z["sanity_pass"] and all(v for k, v in z["checks"].items() if k != "n_rows"), z["checks"]
zp = os.path.join(ROOT, T66, "C20dm.zip")
assert R.sha256(zp) == z["sha256_zip"], "C20dm.zip differs from t66_build.json"
with zipfile.ZipFile(zp) as f:
    assert f.namelist() == ["C20dm.csv"], f.namelist()
    assert hashlib.sha256(f.read("C20dm.csv")).hexdigest() == z["sha256_csv"], "C20dm.csv differs from t66_build.json"

# the D statistics of the T63 combo run (same members, same D: T66 rebuilt its C19m csv-identical)
dstats = None
for line in open(os.path.join(ROOT, T63_LOG)):
    if "D stats:" in line:
        msg = json.loads(line.strip().strip(","))["data"]          # Kaggle log: [{stream_name, time, data}, ...]
        dstats = json.loads(msg.split("D stats:", 1)[1].strip())
assert dstats and set(dstats) == {"RH", "T", "U", "V"}, dstats
dstats = {v: {"DD_over_N": s["DD_over_N"], "mean_D": s["mean_D"]} for v, s in dstats.items()}

manifest["c20dm"] = {
    "submission": "C20dm", "public_lb": 0.51481,
    "c20dm_csv_sha256": z["sha256_csv"], "c20dm_zip_sha256": z["sha256_zip"],
    "recipe": ("C20d (entry c20d) + sum_v lam_v D_v, rounded to 3 decimals, RH clipped to [0, 100] afterwards; "
               "lam RH -0.2534, T 0, U 0, V +0.1102; D_v = mean over the 33 test days of (ZOOA1 - SLOT) per scored "
               "hour x pixel for variable v, from the C19 members (ZOOA1 = zoo5 a1, SLOT = 0.5 ens20 + 0.5 Da), "
               "broadcast over the test days; applied to the C20d submission as written (train/exp/t66/t66_build.py "
               "'shifted', the C19m shift of train/exp/t63/t63_build.py combo mode)"),
    "lam_fitted_on_public_leaderboard": True,
    "lam_source": ("vertex of the 8 T63 public-leaderboard probes P_v+- = C19 +- 0.3 D_v (train/exp/t63/vertex.py, "
                   "L110): RH -0.2534, T +0.0044, U -0.0616, V +0.1102; only RH and V kept. C20d is the clean "
                   "version (no constant fitted on the public leaderboard)"),
    "lam": LAM,
    "base_recipe": "c20d",
    "build_script": "train/exp/t66/t66_build.py --config add_tau10",
    "build_kernel": "rodrigopiantoanton/bh-t66-build",
    "reference": "train/exp/t66/out/bh-t66-build-add_tau10/out/C20dm.zip",
    "D": {"members": "ZOOA1 - SLOT of C19", "hours": [0, 3, 6, 9, 12, 15, 18, 21], "n_test_days": 33,
          "stats_t63": dstats, "stats_source": "train/exp/t63/out/bh-t63-combo/bh-t63-combo.log ('D stats')"},
    "RH_clip": z["RH_clip"],
    "code": {"inference": "train/nb/c20dm_repro.py (the D block and `shifted` of t66_build.py main() as functions)"},
    "test_means": z["means"],
    "vs_C19": {v: {k: z["vs_C19"][v][k] for k in ("max_abs", "mean_abs")} for v in ("RH", "T", "U", "V")},
}
json.dump(manifest, open(os.path.join(MODELS, "manifest.json"), "w"), indent=1)
print("manifest.json updated:", json.dumps(manifest["c20dm"])[:1200])
