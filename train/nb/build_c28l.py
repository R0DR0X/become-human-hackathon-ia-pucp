"""Add the C28l recipe to models/manifest.json (entry "c28l"): C26 (entry "c26") with the Da half of the U-Net slot
replaced by the mean of the 3 full-data two-stage-loss Da seeds (train/exp/t90/dualnet90.py --single-head --split full
--l1-epochs 30: L1 for epochs 1-30, MSE for 31-40; seeds 0, 1, 2), as train/exp/t90/t90_build.py --items L1:item built
it on the private Kaggle CPU kernel rodrigopiantoanton/bh-t90-build (T90 amendment A1).

Where the L1 -> MSE Da weights come from: the private Kaggle GPU kernel rodrigopiantoanton/bh-t90-full (16.2 min on
2x T4) wrote T90L1_full_s{0,1,2}.pt (fp32 EMA state dicts, 35,122,887 bytes each) and their float16 test predictions
T90L1_full_s{0,1,2}_test_scored.npy to its output.  The notebook attaches that kernel output as an input
(kernel_sources) and checks every file against the sha256 here; the weights are not copied into models/ or into a
dataset.  The .pt sha256 values below were computed (T91) from a transient download of that output (Python tempfile,
removed on exit); the *_test_scored.npy sha256 values are the ones t90_build.py recorded on Kaggle (t90_build.json).

Everything else is read from the T90 outputs fetched into the repository (train/exp/t90/out/bh-t90-full/out/*.json,
train/exp/t90/out/bh-t90-build/out/: t90_build.json, C28l.zip is the reference the notebook compares against) and
from the byte copy of dualnet90.py in train/nb/c28l/ (sha256 of copy == original).  Nothing is computed beyond sha256.

  .venv/bin/python train/nb/build_c28l.py            # run from the repository root, < 1 s, reads JSON only

Refuses to overwrite an existing "c28l" entry.
"""
import hashlib, json, os, sys, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import bh_repro as R

T90B = os.path.join("train", "exp", "t90", "out", "bh-t90-build", "out")
T90F = os.path.join("train", "exp", "t90", "out", "bh-t90-full", "out")
COPIES = {"train/nb/c28l/dualnet90.py": "train/exp/t90/dualnet90.py"}
PT_SHA256 = {"T90L1_full_s0.pt": "a2c91b2e6682cb8ee2a8f49739178364526c31e90a9844f7f3f165e706aab455",
             "T90L1_full_s1.pt": "a66c92db0a975f4eb0e0d6896f492443f6aec19434346f69afc2365b5bb4fb67",
             "T90L1_full_s2.pt": "37a0b79b824d34efef0b305cf0505dd1189327b34c3b0467ed046ffbb0163265"}
PT_BYTES = 35122887
SEEDS = [0, 1, 2]
ARGS = ("split", "lags", "epochs", "width", "wc", "cc", "bs", "lr", "wd", "drop", "noise", "ema", "single_head",
        "l1_epochs")

MODELS = os.path.join(ROOT, "models")
manifest = R.load_manifest(MODELS)
assert "c28l" not in manifest, "models/manifest.json already has a c28l entry"
assert "c26" in manifest and "c18a" in manifest, "C28l is built on the c26 entry"
rep = json.load(open(os.path.join(ROOT, T90B, "t90_build.json")))
assert rep["items"] == {"L1": "item"} and not rep["self_test"] and rep["all_pass"], (rep["items"], rep["self_test"])
assert rep["C26_rebuild"]["csv_sha256"] == manifest["c26"]["c26_csv_sha256"], "T90 did not rebuild the manifest's C26"
assert rep["alpha_rh"] == manifest["c26"]["h00_rh"]["alpha_rh"], rep["alpha_rh"]
assert rep["coef_C26_00UTC_RH"] == manifest["c26"]["coef_00UTC_RH"], rep["coef_C26_00UTC_RH"]
assert max(rep["rollout"]["rerun_vs_stored_AR_max_abs"]) == 0.0 and rep["rollout"]["lam"][1] == manifest["c26"]["rollout"]["lam"]
assert rep["ens_recovery"]["max_abs_slot_residual"] == 0.0, rep["ens_recovery"]
for s in SEEDS:                                   # the Da half of the C19 / C26 slot was the c18a Da
    assert rep["inputs"]["da"][f"s{s}"]["sha256"] == manifest["c18a"]["da"]["test_scored_sha256"][f"T52Da_full_s{s}_test_scored.npy"]
z = rep["zips"]["C28l"]
assert z["sanity_pass"] and all(v for k, v in z["checks"].items() if k != "n_rows"), z["checks"]
zp = os.path.join(ROOT, T90B, "C28l.zip")
assert R.sha256(zp) == z["sha256_zip"], "C28l.zip differs from t90_build.json"
with zipfile.ZipFile(zp) as f:
    assert f.namelist() == ["C28l.csv"], f.namelist()
    assert hashlib.sha256(f.read("C28l.csv")).hexdigest() == z["sha256_csv"], "C28l.csv differs from t90_build.json"

runs = {}
for s in SEEDS:
    n = f"T90L1_full_s{s}"
    j = json.load(open(os.path.join(ROOT, T90F, f"{n}.json")))
    assert j["model"] == "T47 dualnet --single-head --l1-epochs 30" and j["at00"] == "model" and j["args"]["seed"] == s, j["args"]
    assert [h["loss_kind"] for h in j["hist"]] == ["l1"] * 30 + ["mse"] * 10, n
    assert rep["inputs"]["t90"][n]["file"].endswith(f"bh-t90-full/out/{n}_test_scored.npy"), rep["inputs"]["t90"][n]
    runs[s] = j
args = {k: runs[0]["args"][k] for k in ARGS}
for s in SEEDS:                                   # every seed: the same args except the seed and name
    assert {k: runs[s]["args"][k] for k in ARGS} == args, (s, runs[s]["args"])
    assert {k: v for k, v in runs[s]["args"].items() if k not in ("name", "seed", "out", "l1_epochs")} == \
        {k: v for k, v in runs[0]["args"].items() if k not in ("name", "seed", "out", "l1_epochs")}
c18 = manifest["c18a"]["da"]["args"]
assert {k: args[k] for k in c18} == c18 and args["l1_epochs"] == 30, "the L1 seeds are Da plus --l1-epochs 30"

sha = {}
for copy, orig in COPIES.items():
    a = hashlib.sha256(open(os.path.join(ROOT, copy), "rb").read()).hexdigest()
    b = hashlib.sha256(open(os.path.join(ROOT, orig), "rb").read()).hexdigest()
    assert a == b, f"{copy} is not a byte copy of {orig}"
    sha[copy] = a

manifest["c28l"] = {
    "submission": "C28l", "public_lb": 0.51504,
    "c28l_csv_sha256": z["sha256_csv"], "c28l_zip_sha256": z["sha256_zip"],
    "recipe": ("C26 (entry c26) with the Da half of the U-Net slot replaced by the L1 -> MSE Da: SLOT = 0.5 ens20 + "
               "0.5 DAL for all variables, DAL = float32 mean of the 3 full-data two-stage-loss Da seeds' float16 test "
               "predictions (RH clipped per seed) on the scored hours; everything else as C26 (00 UTC RH rebuild, "
               "alpha_RH 0.7049, rollout, coefficients; the U/V gate acts on the new slot) "
               "(train/exp/t90/t90_build.py --items L1:item, T90 amendment A1)"),
    "base_recipe": "c26",
    "slot": {"ens20": 0.5, "da_l1": 0.5},
    "da_l1": {
        "script": "train/exp/t90/dualnet90.py --single-head --split full --l1-epochs 30 (byte copy train/nb/c28l/dualnet90.py)",
        "loss": "L1 (mean absolute error of the normalised residual) for epochs 1-30, then MSE for epochs 31-40; "
                "schedule, EMA 0.999 readout and everything else as Da (c18a)",
        "inference": ("train/nb/da_repro.py prepare / predict_da (the Da predict path; --l1-epochs only changes the "
                      "training loss, and the network, data preparation, make_batch and predict of dualnet90.py equal "
                      "dualnet.py's: c28l_repro.same_inference_code)"),
        "args": args, "seeds": SEEDS,
        "files": PT_SHA256,
        "bytes": {f: PT_BYTES for f in PT_SHA256},
        "dtype": "float32 EMA state dict",
        "params": runs[0]["params"], "coarse_params": runs[0]["coarse_params"], "loss_rows": runs[0]["loss_rows"],
        "final_loss": {f"s{s}": runs[s]["hist"][-1]["loss"] for s in SEEDS},
        "source_kernel": "rodrigopiantoanton/bh-t90-full",
        "test_scored_sha256": {f"T90L1_full_s{s}_test_scored.npy": rep["inputs"]["t90"][f"T90L1_full_s{s}"]["sha256"]
                               for s in SEEDS},
        "minus_da_mean": rep["slot"]["L1"]["DAx_minus_DA3_mean"],
        "minus_da_mean_abs": rep["slot"]["L1"]["DAx_minus_DA3_mean_abs"],
        "minus_da_source": "t90_build.json 'slot' (DAL - mean of the c18a Da seeds on the scored test rows; RH, T, U, V)",
    },
    "build_script": "train/exp/t90/t90_build.py --items L1:item",
    "build_kernel": "rodrigopiantoanton/bh-t90-build",
    "reference": "train/exp/t90/out/bh-t90-build/out/C28l.zip",
    "code": {"inference": ("train/nb/da_repro.py with the T90L1 weights, train/nb/c28l_repro.py (find_l1, train_l1, "
                           "same_inference_code) and the C26 path (train/nb/c26_repro.py) with the new slot"),
             "copies": COPIES, "copies_sha256": sha},
    "test_means": z["means"],
    "vs_C26": {v: {k: z["vs_C26"][v][k] for k in ("max_abs", "mean_abs", "mean_abs_00", "mean_abs_03_21")}
               for v in ("RH", "T", "U", "V")},
}
json.dump(manifest, open(os.path.join(MODELS, "manifest.json"), "w"), indent=1)
print("manifest.json updated:", json.dumps(manifest["c28l"])[:800])
