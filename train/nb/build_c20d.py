"""Add the C20d recipe to models/manifest.json (entry "c20d"): C19 (entry "c19") plus the T66 dry-regime zoo member
add_tau10 (train/exp/t66/t66_build.py --config add_tau10, private Kaggle CPU kernel rodrigopiantoanton/bh-t66-build):
the zoo slot at 03..21 UTC becomes (5 ZOOA1 + DRY_tau10) / 6, everything else as C19.

Everything here is read from the T66 build outputs fetched into the repository
(train/exp/t66/out/bh-t66-build-add_tau10/out/: t66_build.json, C20d.txt; C20d.zip is the reference the notebook
compares against) and from the byte copy of t66_lib.py in train/nb/c20d/ (sha256 of copy == original).  Nothing is
computed beyond sha256.

  .venv/bin/python train/nb/build_c20d.py            # run from the repository root, < 1 s, reads JSON only

Refuses to overwrite an existing "c20d" entry.
"""
import hashlib, json, os, sys, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import bh_repro as R

T66 = os.path.join("train", "exp", "t66", "out", "bh-t66-build-add_tau10", "out")
COPIES = {"train/nb/c20d/t66_lib.py": "train/exp/t66/t66_lib.py"}
CONFIG = "add_tau10"

MODELS = os.path.join(ROOT, "models")
manifest = R.load_manifest(MODELS)
assert "c20d" not in manifest, "models/manifest.json already has a c20d entry"
assert "c19" in manifest, "C20d is built on the c19 entry"
rep = json.load(open(os.path.join(ROOT, T66, "t66_build.json")))
assert rep["config"] == CONFIG, rep["config"]
assert rep["C19_rebuild"]["equals_zip_csv"] and rep["C19_rebuild"]["csv_sha256"] == manifest["c19"]["c19_csv_sha256"], \
    "T66 did not rebuild the manifest's C19"
assert max(rep["zoo_refit"]["base_vs_ZOOA1_03_21_max_abs"]) == 0.0, rep["zoo_refit"]
z = rep["zips"]["C20d"]
assert z["sanity_pass"] and all(v for k, v in z["checks"].items() if k != "n_rows"), z["checks"]
zp = os.path.join(ROOT, T66, "C20d.zip")
assert R.sha256(zp) == z["sha256_zip"], "C20d.zip differs from t66_build.json"
with zipfile.ZipFile(zp) as f:
    assert f.namelist() == ["C20d.csv"], f.namelist()
    assert hashlib.sha256(f.read("C20d.csv")).hexdigest() == z["sha256_csv"], "C20d.csv differs from t66_build.json"

sha = {}
for copy, orig in COPIES.items():
    a = hashlib.sha256(open(os.path.join(ROOT, copy), "rb").read()).hexdigest()
    b = hashlib.sha256(open(os.path.join(ROOT, orig), "rb").read()).hexdigest()
    assert a == b, f"{copy} is not a byte copy of {orig}"
    sha[copy] = a

manifest["c20d"] = {
    "submission": "C20d", "public_lb": 0.51425,
    "c20d_csv_sha256": z["sha256_csv"], "c20d_zip_sha256": z["sha256_zip"],
    "recipe": ("C19 (entry c19) with the zoo slot at 03..21 UTC = (5 ZOOA1 + DRY_tau10) / 6, RH clipped (config "
               "add_tau10 of train/exp/t66/PREREG.md); DRY_tau10 = zoo5 a1 (HLc5, HLd_tau30, HLg_lag6, HLf_lag0 in "
               "mode a1, GLtau30) refitted on all training days with the extra row weight e(t) = 1 from 2024-05-26 "
               "00 UTC on and exp(-(onset - t) / 10 d) before, RH-clipped mean of the 5 members; 00 UTC zoo rows = "
               "ZOOA1; the U/V distance gate moves weight to this zoo slot; coefficients, rollout, LGBr, U-Net slot "
               "and 00 UTC model as C19 (train/exp/t66/t66_build.py)"),
    "base_recipe": "c19",
    "build_script": "train/exp/t66/t66_build.py --config add_tau10",
    "build_kernel": "rodrigopiantoanton/bh-t66-build",
    "reference": "train/exp/t66/out/bh-t66-build-add_tau10/out/C20d.zip",
    "dry_zoo": {"config": CONFIG, "use": "add", "weight": "tau10", "onset": "2024052600", "tau_days": 10.0,
                "members": ["HLc5", "HLd_tau30", "HLg_lag6", "GLtau30", "HLf_lag0"],
                "code": "t66_lib.member66(names=['base', 'tau10']) + t66_lib.mean_members; 'base' checked == ZOOA1",
                "DRY_minus_ZOOA1_03_21_mean": rep["zoo_refit"]["DRY_minus_ZOOA1_03_21_mean"],
                "ZN_minus_ZOOA1_03_21_mean_abs": rep["zoo_refit"]["ZN_minus_ZOOA1_03_21_mean_abs"]},
    "coef": "c19",
    "code": {"inference": "train/nb/c20d_repro.py (the zoo refit block of t66_build.py main() as a function) + "
                          "train/nb/c19_repro.assemble_c19 with ZOOA1 replaced",
             "copies": COPIES, "copies_sha256": sha},
    "test_means": z["means"],
    "vs_C19": {v: {k: z["vs_C19"][v][k] for k in ("max_abs", "mean_abs")} for v in ("RH", "T", "U", "V")},
}
json.dump(manifest, open(os.path.join(MODELS, "manifest.json"), "w"), indent=1)
print("manifest.json updated:", json.dumps(manifest["c20d"])[:800])
