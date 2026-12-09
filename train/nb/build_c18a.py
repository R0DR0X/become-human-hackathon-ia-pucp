"""Add the C18a recipe to models/manifest.json (entry "c18a"): C17b's recipe (entry "c17b") with the U-Net slot
0.5 ens20 + 0.5 mean of the 3 full-data Da nets (train/exp/t46/dualnet.py --single-head --split full, seeds 0, 1, 2;
train/exp/t52/t52_build.py), the Da training args, and the name, size and sha256 of each Da weight file.

Where the Da weights come from: the private Kaggle GPU kernel rodrigopiantoanton/bh-t52-da (T52, 16 min on 2x T4)
wrote T52Da_full_s{0,1,2}.pt (fp32 EMA state dicts, 35,122,887 bytes each) and their float16 test predictions
T52Da_full_s{0,1,2}_test_scored.npy to its output.  The notebook attaches that kernel output as an input
(kernel_sources) and checks every file against the sha256 here; the weights are not copied into models/ or into a
dataset.  The .pt sha256 values below were computed (T59) from a transient download of that output (Python
tempfile, removed on exit); the *_test_scored.npy sha256 values are the ones t52_build.py recorded on Kaggle
(train/exp/out/cands/C18a.json).

  .venv/bin/python train/nb/build_c18a.py            # run from the repository root, < 1 s, reads JSON only

Refuses to overwrite an existing "c18a" entry.
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import bh_repro as R

PT_SHA256 = {"T52Da_full_s0.pt": "ed594e73a16539883c4f4fab0471036b680f74fc58affa83f8fd211e46ead7be",
             "T52Da_full_s1.pt": "bf5f29922b5e18516ea641bdd27468e62fea703b1a34cb773bc8ed7fe830dd56",
             "T52Da_full_s2.pt": "d0a3764ac36e6d58c40800f41c03f70e760a5308831b80cad236cab20035d0a1"}
SEEDS = [0, 1, 2]
ARGS = ("split", "lags", "epochs", "width", "wc", "cc", "bs", "lr", "wd", "drop", "noise", "ema", "single_head")

MODELS = os.path.join(ROOT, "models")
manifest = R.load_manifest(MODELS)
assert "c18a" not in manifest, "models/manifest.json already has a c18a entry"
assert "c17b" in manifest, "C18a is built on the c17b entry"
c18 = json.load(open(os.path.join(ROOT, "train", "exp", "out", "cands", "C18a.json")))
assert c18["slot"] == "0.5 ens20 + 0.5 mean(T52Da_full_s0, s1, s2)", c18["slot"]
assert c18["coef"] == manifest["c17b"]["coef"], "C18a was not assembled with the stored C17b coefficients"

runs = {}
for s in SEEDS:
    j = json.load(open(os.path.join(ROOT, "train", "exp", "t52", "out", "bh-t52-da", "out", f"T52Da_full_s{s}.json")))
    assert j["model"] == "T47 dualnet --single-head" and j["at00"] == "model" and j["args"]["seed"] == s, j["args"]
    runs[s] = j
args = {k: runs[0]["args"][k] for k in ARGS}
for s in SEEDS:                                   # every seed: the same args except the seed and name
    assert {k: runs[s]["args"][k] for k in ARGS} == args, (s, runs[s]["args"])
    assert c18["da"][f"s{s}"]["pt_bytes"] == 35122887 and c18["da"][f"s{s}"]["params"] == runs[s]["params"]

manifest["c18a"] = {
    "submission": "C18a", "public_lb": 0.51259, "c18a_csv_sha256": c18["sha256_csv"], "c18a_zip_sha256": c18["sha256_zip"],
    "recipe": ("C17b (entry c17b: zoo5, LGBr, per-variable coefficients, 00 UTC model) with the U-Net slot "
               "= 0.5 ens20 + 0.5 Da, Da = float32 mean of the 3 seeds' float16 test predictions (RH clipped per "
               "seed) on the scored hours (train/exp/t52/t52_build.py)"),
    "base_recipe": "c17b",
    "slot": {"ens20": 0.5, "da": 0.5},
    "da": {
        "script": "train/exp/t46/dualnet.py (unchanged; --single-head --split full)",
        "inference": "train/nb/da_repro.py (copy of the predict path of dualnet.py main())",
        "args": args, "seeds": SEEDS,
        "files": PT_SHA256,
        "bytes": {f: 35122887 for f in PT_SHA256},
        "dtype": "float32 EMA state dict",
        "params": runs[0]["params"], "coarse_params": runs[0]["coarse_params"], "loss_rows": runs[0]["loss_rows"],
        "final_loss": {f"s{s}": runs[s]["hist"][-1]["loss"] for s in SEEDS},
        "source_kernel": "rodrigopiantoanton/bh-t52-da",
        "test_scored_sha256": {f"T52Da_full_s{s}_test_scored.npy": c18["da"][f"s{s}"]["sha256"] for s in SEEDS},
    },
}
json.dump(manifest, open(os.path.join(MODELS, "manifest.json"), "w"), indent=1)
print("manifest.json updated:", json.dumps(manifest["c18a"])[:600])
