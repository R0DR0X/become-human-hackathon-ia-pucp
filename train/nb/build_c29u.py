"""Add the C29u recipe to models/manifest.json (entry "c29u"): C28l (entry "c28l") with the ens20 half of the U-Net slot
replaced by 0.5 ens20 + 0.5 mean of the 6 full-data L1 -> MSE W64 U-Nets (train/exp/t92/unet92.py --split full
--l1-epochs 26, the plain F64 member of ens20 otherwise: L1 for epochs 1-26, MSE for 27-35; seeds 0-5), as
train/exp/t92/t92_build.py --uv item built it on the private Kaggle CPU kernel rodrigopiantoanton/bh-t92-build (step 4).

Where the UL weights come from: the 6 full-data runs ran on a private Colab T4 (T92, L152) and were relayed as the
private Kaggle dataset rodrigopiantoanton/bh-t92-cfull (byte copies: T92UL_full_s{0..5}.pt, fp32 EMA state dicts of
32,910,726 bytes, their float16 test predictions T92UL_full_s{0..5}_test.npy and run json).  The notebook attaches that
dataset as an input and checks every file against the sha256 here; the weights are not copied into models/.  The sha256
values below are those of the relay (train/exp/t92/out/colab-full/bh-t92-cfull_sha256.json); the *_test.npy values are
cross-checked against the ones t92_build.py recorded on Kaggle from the dataset (t92_build.json).

Everything else is read from the T92 outputs fetched into the repository (train/exp/t92/out/colab-full/*.json,
train/exp/t92/out/bh-t92-build/out/: t92_build.json, C29u.zip is the reference the notebook compares against) and from
the byte copy of unet92.py in train/nb/c29u/ (sha256 of copy == original).  Nothing is computed beyond sha256.

  .venv/bin/python train/nb/build_c29u.py            # run from the repository root, < 1 s, reads JSON only

Refuses to overwrite an existing "c29u" entry.
"""
import hashlib, json, os, sys, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "train", "exp", "t92"))
import bh_repro as R
from t92_runs import args_ok, L1_EPOCHS, FULL_SEEDS

T92B = os.path.join("train", "exp", "t92", "out", "bh-t92-build", "out")
T92F = os.path.join("train", "exp", "t92", "out", "colab-full")
COPIES = {"train/nb/c29u/unet92.py": "train/exp/t92/unet92.py"}
PT_BYTES = 32910726
SEEDS = list(FULL_SEEDS)

MODELS = os.path.join(ROOT, "models")
manifest = R.load_manifest(MODELS)
assert "c29u" not in manifest, "models/manifest.json already has a c29u entry"
assert "c28l" in manifest and "c28lm2" in manifest, "C29u is built on the c28l entry"
c28l = manifest["c28l"]
rep = json.load(open(os.path.join(ROOT, T92B, "t92_build.json")))
assert rep["uv"] == "item" and not rep["self_test"] and rep["all_pass"], (rep["uv"], rep["self_test"])
assert rep["C28l_rebuild"]["equals_t90_csv"] and rep["C28l_rebuild"]["csv_sha256"] == c28l["c28l_csv_sha256"]
assert rep["C28lm2_rebuild"]["csv_sha256"] == manifest["c28lm2"]["c28lm2_csv_sha256"]
assert rep["C26_rebuild"]["csv_sha256"] == manifest["c26"]["c26_csv_sha256"], "T92 did not rebuild the manifest's C26"
assert rep["alpha_rh"] == manifest["c26"]["h00_rh"]["alpha_rh"] and rep["coef_C26_00UTC_RH"] == manifest["c26"]["coef_00UTC_RH"]
assert rep["ens_recovery"]["max_abs_slot_residual"] == 0.0, rep["ens_recovery"]
for s in (0, 1, 2):                                   # the Da / DaL inputs are those of the c18a / c28l entries
    assert rep["inputs"]["da"][f"s{s}"]["sha256"] == manifest["c18a"]["da"]["test_scored_sha256"][f"T52Da_full_s{s}_test_scored.npy"]
    assert rep["inputs"]["t90_l1"][f"s{s}"]["sha256"] == c28l["da_l1"]["test_scored_sha256"][f"T90L1_full_s{s}_test_scored.npy"]
z = rep["zips"]["C29u"]
assert z["sanity_pass"] and all(v for k, v in z["checks"].items() if k != "n_rows"), z["checks"]
zp = os.path.join(ROOT, T92B, "C29u.zip")
assert R.sha256(zp) == z["sha256_zip"], "C29u.zip differs from t92_build.json"
with zipfile.ZipFile(zp) as f:
    assert f.namelist() == ["C29u.csv"], f.namelist()
    assert hashlib.sha256(f.read("C29u.csv")).hexdigest() == z["sha256_csv"], "C29u.csv differs from t92_build.json"

relay = json.load(open(os.path.join(ROOT, T92F, "bh-t92-cfull_sha256.json")))
f64 = next(m for m in manifest["members"] if m["name"] == "F64_s0")["args"]
runs, pt, npy = {}, {}, {}
for s in SEEDS:
    n = f"T92UL_full_s{s}"
    jf = os.path.join(ROOT, T92F, f"{n}.json")
    assert R.sha256(jf) == relay[f"{n}.json"], f"{n}.json differs from the relayed copy"
    j = json.load(open(jf))
    assert args_ok(j, "UL", "full", s), (n, j["args"])
    assert {k: j["args"][k] for k in f64 if k not in ("name", "seed")} == {k: v for k, v in f64.items() if k not in ("name", "seed")}, n
    assert rep["inputs"]["t92"][n]["file"].endswith(f"bh-t92-cfull/{n}_test.npy"), rep["inputs"]["t92"][n]
    assert rep["inputs"]["t92"][n]["sha256"] == relay[f"{n}_test.npy"], f"{n}_test.npy: Kaggle sha256 != relay sha256"
    runs[s] = j
    pt[f"{n}.pt"] = relay[f"{n}.pt"]
    npy[f"{n}_test.npy"] = relay[f"{n}_test.npy"]
# the stored args: those of the F64 member of ens20 (models/manifest.json "members") plus l1_epochs; every other
# unet.py option is at its default (t92_runs.args_ok), as in the ens20 member entries
args = {k: runs[0]["args"][k] for k in f64 if k not in ("name", "seed")}
args["l1_epochs"] = L1_EPOCHS
assert args["l1_epochs"] == 26 and args["split"] == "full" and args["width"] == 64 and args["epochs"] == 35

sha = {}
for copy, orig in COPIES.items():
    a = hashlib.sha256(open(os.path.join(ROOT, copy), "rb").read()).hexdigest()
    b = hashlib.sha256(open(os.path.join(ROOT, orig), "rb").read()).hexdigest()
    assert a == b, f"{copy} is not a byte copy of {orig}"
    sha[copy] = a

manifest["c29u"] = {
    "submission": "C29u", "public_lb": 0.51510,
    "c29u_csv_sha256": z["sha256_csv"], "c29u_zip_sha256": z["sha256_zip"],
    "recipe": ("C28l (entry c28l) with the ens20 half of the U-Net slot replaced by ENSu = 0.5 ens20 + 0.5 UL6 for all "
               "variables: SLOT = 0.5 ENSu + 0.5 DAL, UL6 = float32 mean of the 6 full-data L1 -> MSE W64 U-Nets' float16 "
               "test predictions on the scored hours (ENSu in float64, SLOT cast to float32); DAL and everything else "
               "as C28l / C26 (00 UTC RH rebuild, alpha_RH 0.7049, rollout, coefficients; the U/V gate acts on the new "
               "slot) (train/exp/t92/t92_build.py --uv item, step 4)"),
    "base_recipe": "c28l",
    "ens_half": {"ens20": 0.5, "ul": 0.5},
    "slot": {"ens_half": 0.5, "da_l1": 0.5},
    "ul": {
        "script": "train/exp/t92/unet92.py --split full --l1-epochs 26 (byte copy train/nb/c29u/unet92.py)",
        "member": "the plain F64 member of ens20 (models/manifest.json members F64_s0..4) plus --l1-epochs 26",
        "loss": "L1 (mean absolute error of the C-normalised residual) for epochs 1-26, then MSE for epochs 27-35; "
                "OneCycle schedule, EMA 0.999 readout and everything else as the F64 member",
        "inference": ("bh_repro.predict_member on train/exp/unet.py (the ens20 inference path; --l1-epochs only changes "
                      "the training loss: unet92.py = unet.py + the T92 hunks, none in the inference path, "
                      "c29u_repro.same_inference_code); float16 per seed as unet.py stores <name>_test.npy"),
        "args": args, "seeds": SEEDS, "variant": "plain",
        "files": pt,
        "bytes": {f: PT_BYTES for f in pt},
        "dtype": "float32 EMA state dict",
        "params": runs[0]["params"],
        "final_loss": {f"s{s}": runs[s]["hist"][-1]["loss"] for s in SEEDS},
        "minutes_t4": {f"s{s}": round(runs[s]["minutes"], 2) for s in SEEDS},
        "trained_on": "private Colab T4 session t92 (train/exp/t92/colab_t92.sh), 2026-12-03 16:17-16:59 UTC",
        "source_dataset": "rodrigopiantoanton/bh-t92-cfull",
        "sha256_source": "train/exp/t92/out/colab-full/bh-t92-cfull_sha256.json (the relay); *_test.npy also = t92_build.json",
        "test_sha256": npy,
        "minus_ens_mean": rep["slot"]["UL6_minus_ENS_mean"],
        "minus_ens_mean_abs": rep["slot"]["UL6_minus_ENS_mean_abs"],
        "minus_ens_source": "t92_build.json 'slot' (UL6 - ens20 on the scored test rows; RH, T, U, V)",
    },
    "build_script": "train/exp/t92/t92_build.py --uv item",
    "build_kernel": "rodrigopiantoanton/bh-t92-build",
    "reference": "train/exp/t92/out/bh-t92-build/out/C29u.zip",
    "code": {"inference": ("bh_repro.predict_member (unet.py) with the T92UL weights, train/nb/c29u_repro.py (find_ul, "
                           "train_ul, same_inference_code) and the C28l path (train/nb/c28l_repro.py, c26_repro.py) with "
                           "the new ens20 half"),
             "copies": COPIES, "copies_sha256": sha},
    "test_means": z["means"],
    "vs_C28l": {v: {k: z["vs_C28l"][v][k] for k in ("max_abs", "mean_abs", "mean_abs_00", "mean_abs_03_21")}
                for v in ("RH", "T", "U", "V")},
}
json.dump(manifest, open(os.path.join(MODELS, "manifest.json"), "w"), indent=1)
print("manifest.json updated:", json.dumps(manifest["c29u"])[:800])
