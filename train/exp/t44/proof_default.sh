#!/usr/bin/env bash
# T44 default-path proof (as train/exp/t31/proof_default.sh), run on the Colab VM on CPU (CUDA hidden, deterministic):
#  1) train/exp/t10_check.py on the HEAD unet.py (old/exp/unet.py) and on the edited one: prepared tensors (incl.
#     base_t), features of every sample, first batch, initial weights and first-batch loss must be identical;
#  2) 1-epoch runs of both (no --light): val/test predictions, saved weights and the json (minus wall time, --out and
#     the new base_npz arg) identical.
# Results in out/t44/proof/ (cwd /content/bh).  Scratch in a mktemp dir under /tmp on the VM (discarded with the VM).
set -u
cd /content/bh
mkdir -p out/t44/proof
W=$(mktemp -d)
ARGS="--lags=-2,-1,0,1,2 --target bias --width 64 --lr 1e-3 --seed 0"
export CUDA_VISIBLE_DEVICES=""
python train/exp/t10_check.py old/exp/unet.py --name chk $ARGS --light --out "$W/c_old" > out/t44/proof/t10_check_old.json 2> "$W/e1"
python train/exp/t10_check.py train/exp/unet.py --name chk $ARGS --light --out "$W/c_new" > out/t44/proof/t10_check_new.json 2> "$W/e2"
python old/exp/unet.py --name e1 $ARGS --epochs 1 --out "$W/old" > "$W/log_old" 2>&1
python train/exp/unet.py --name e1 $ARGS --epochs 1 --out "$W/new" > "$W/log_new" 2>&1
python - "$W" > out/t44/proof/proof.json <<'EOF'
import hashlib, json, sys
import numpy as np, torch
W = sys.argv[1]
h = lambda b: hashlib.sha256(b).hexdigest()[:16]
o, n = (json.load(open(f"out/t44/proof/t10_check_{k}.json")) for k in ("old", "new"))
r = {"t10_check_fields": len(o), "t10_check_identical": o == n,
     "t10_check_diff": sorted(k for k in set(o) | set(n) if o.get(k) != n.get(k))}
for f in ("e1_val.npy", "e1_test.npy"):
    a_, b_ = (open(f"{W}/{k}/{f}", "rb").read() for k in ("old", "new"))
    r[f] = {"old": h(a_), "new": h(b_), "identical": a_ == b_}
r["e1_hashes_equal_T23_T31_proofs"] = (r["e1_val.npy"]["new"], r["e1_test.npy"]["new"]) == ("405dc1e5d1c13cad", "99331ec0c632ce48")
so, sn = (torch.load(f"{W}/{k}/e1.pt") for k in ("old", "new"))
r["state_dict_identical"] = so.keys() == sn.keys() and all(torch.equal(so[k], sn[k]) for k in so)
jo, jn = (json.load(open(f"{W}/{k}/e1.json")) for k in ("old", "new"))
for j in (jo, jn):
    j.pop("minutes"); j["args"].pop("out"); [j["args"].pop(k_, None) for k_ in ("recency_tau", "recency_floor", "skip_hours", "var_weights")]
r["json_identical_minus_minutes_out_and_new_arg"] = jo == jn
r["new_json_t44_args"] = {k_: json.load(open(f"{W}/new/e1.json"))["args"].get(k_) for k_ in ("recency_tau", "recency_floor", "skip_hours", "var_weights")}
r["val_score_old_new"] = [json.load(open(f"{W}/{k}/e1.json")).get("val_score") for k in ("old", "new")]
print(json.dumps(r, indent=1))
EOF
cat out/t44/proof/proof.json
tail -n 3 "$W/e1" "$W/e2" "$W/log_old" "$W/log_new"
echo PROOFDONE
