"""Add the C19 recipe to models/manifest.json (entry "c19"): C18a (entry "c18a", itself C17b + Da) plus the three
pre-registered pieces of T62 (train/exp/t62/t62_build.py, private Kaggle CPU kernel rodrigopiantoanton/bh-t62-build):
the T58 rollout member AR with its own weight per variable (RH 0.15, T 0.15, U 0, V 0.10), zoo5 with the 4 hour-local
members refitted in the non-circular a1 mode of train/exp/t43/zoo43.py, and the U/V distance gate (kappa 0.12, d0 1.5).

Everything here is read from the T62 build outputs fetched into the repository (train/exp/t62/out/bh-t62-build/out/:
C19.json, t62_build.json; C19.zip is the reference the notebook compares against) and from the byte copies of the
T58/T43 code in train/nb/c19/ (sha256 of copy == original).  Nothing is computed beyond sha256.

  .venv/bin/python train/nb/build_c19.py            # run from the repository root, < 1 s, reads JSON only

Refuses to overwrite an existing "c19" entry.
"""
import hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import bh_repro as R

T62 = os.path.join("train", "exp", "t62", "out", "bh-t62-build", "out")
COPIES = {"train/nb/c19/t54_lib.py": "train/exp/t58/t54_lib.py",
          "train/nb/c19/t58_lib.py": "train/exp/t58/t58_lib.py",
          "train/nb/c19/zoo43.py": "train/exp/t43/zoo43.py"}
W_R = [0.15, 0.15, 0.0, 0.10]
KAPPA, D0 = 0.12, 1.5

MODELS = os.path.join(ROOT, "models")
manifest = R.load_manifest(MODELS)
assert "c19" not in manifest, "models/manifest.json already has a c19 entry"
assert "c18a" in manifest and "c17b" in manifest, "C19 is built on the c18a and c17b entries"
c19 = json.load(open(os.path.join(ROOT, T62, "C19.json")))
rep = json.load(open(os.path.join(ROOT, T62, "t62_build.json")))
assert c19["sanity_pass"] and all(v for k, v in c19["checks"].items() if k != "n_rows"), c19["checks"]
assert R.sha256(os.path.join(ROOT, T62, "C19.zip")) == c19["sha256_zip"], "C19.zip differs from C19.json"
assert rep["coef_C17b"] == manifest["c17b"]["coef"], "T62 did not use the stored C17b coefficients"
assert rep["w_R_C19"] == W_R and rep["kappa"] == KAPPA and rep["D0"] == D0, (rep["w_R_C19"], rep["kappa"], rep["D0"])
assert rep["C18r_rebuilt_equals_zip_csv"], "T62's C18r rebuild was not byte-identical"
assert rep["gate"]["n_d_gt_D0"] == 19 and rep["gate"]["max_abs_vs_t54_d_test"] < 2e-3, rep["gate"]
for s in ("s0", "s1", "s2"):                     # T62 used the same Da test predictions as C18a
    f = os.path.basename(rep["da"][s]["file"])
    assert manifest["c18a"]["da"]["test_scored_sha256"][f] == rep["da"][s]["sha256"], f

sha = {}
for copy, orig in COPIES.items():
    a = hashlib.sha256(open(os.path.join(ROOT, copy), "rb").read()).hexdigest()
    b = hashlib.sha256(open(os.path.join(ROOT, orig), "rb").read()).hexdigest()
    assert a == b, f"{copy} is not a byte copy of {orig}"
    sha[copy] = a

manifest["c19"] = {
    "submission": "C19", "public_lb": 0.51392,
    "c19_csv_sha256": c19["sha256_csv"], "c19_zip_sha256": c19["sha256_zip"],
    "recipe": ("C18a (entry c18a: U-Net slot 0.5 ens20 + 0.5 Da; entry c17b: zoo5, LGBr, coefficients, 00 UTC model) "
               "+ (1) the T58 rollout member AR in its own slot, weight per variable w_R taken proportionally from the "
               "other slots (RH 0.15, T 0.15, U 0, V 0.10); (2) zoo5 with HLc5, HLd_tau30, HLg_lag6, HLf_lag0 refitted "
               "at 03..21 UTC in mode a1 (non-circular hour distance, 00 UTC rows out of the fits), GLtau30 and the "
               "00 UTC rows unchanged; (3) U/V distance gate: per test day the U-Net slot weight of U and V moves to "
               "zoo by min(w0, kappa * max(0, d - d0)), d = Mahalanobis distance of the day's domain-mean interpolated "
               "GFS (U, V) from the training days, scaled by 1 - alpha at 00 UTC (train/exp/t62/t62_build.py)"),
    "base_recipe": "c18a",
    "build_script": "train/exp/t62/t62_build.py",
    "build_kernel": "rodrigopiantoanton/bh-t62-build",
    "reference": "train/exp/t62/out/bh-t62-build/out/C19.zip",
    "rollout": {"w_R": dict(zip(("RH", "T", "U", "V"), W_R)), "code": "t58_lib.ar_member(fold='full') + t58_lib.ar_fields",
                "k_state": 75, "k_gfs": 25, "ar_lags": [-1, 0, 1], "inner_days": 14,
                "lam_grid": [1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0], "lam": rep["R"]["lam"],
                "basis_explained_var": rep["R"]["basis_explained_var"], "n_transitions": rep["R"]["n_transitions"]},
    "zoo_a1": {"refit_a1": ["HLc5", "HLd_tau30", "HLg_lag6", "HLf_lag0"], "kept": ["GLtau30"], "mode": "a1",
               "code": "zoo43.member43(mode a1) at 03..21 UTC; 00 UTC rows = zoo5",
               "mean_abs_vs_zoo5_03_21": rep["zooa1"]["mean_abs_vs_ZOO5_03_21"]},
    "gate": {"vars": ["U", "V"], "kappa": KAPPA, "d0": D0, "days": rep["gate"]["days"], "d_test": rep["gate"]["d_test"],
             "n_days_d_gt_d0": rep["gate"]["n_d_gt_D0"], "mean_shift_scored": rep["gate"]["mean_shift_scored"]},
    "coef": c19["coef"],
    "code": {"inference": "train/nb/c19_repro.py (the C19 blocks of t62_build.py main() as functions)",
             "copies": COPIES, "copies_sha256": sha},
    "test_means": c19["means"],
}
json.dump(manifest, open(os.path.join(MODELS, "manifest.json"), "w"), indent=1)
print("manifest.json updated:", json.dumps({k: v for k, v in manifest["c19"].items() if k != "coef"})[:800])
