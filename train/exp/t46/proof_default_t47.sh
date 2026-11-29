#!/usr/bin/env bash
# T47 default-path proof (as train/exp/t44/proof_default.sh), run ON the Colab VM on CPU (CUDA hidden, deterministic),
# niced below the GPU sweep: the T46 dualnet.py (git HEAD 5aff943, uploaded as train/exp/t46old/dualnet.py) against the
# T47 one (train/exp/t46/dualnet.py) with the T46 default arguments:
#  1) `--check-fine` digests (prepared tensors and the fine/coarse-stem features of every sample) identical;
#  2) 1-epoch runs (no --light): val scored-hour / head-03 00 UTC / test files, saved weights and the json (minus wall
#     time and --out) identical.
# Results in out/t46/t47_proof/ (cwd /content/bh).  Scratch in a mktemp dir under /tmp on the VM (discarded with the VM).
set -u
cd /content/bh
P=out/t46/t47_proof; mkdir -p $P
W=$(mktemp -d)
export CUDA_VISIBLE_DEVICES=""
A="--split V1 --seed 0"
for k in old new; do
  f=train/exp/t46/dualnet.py; [ $k = old ] && f=train/exp/t46old/dualnet.py
  if [ ! -s $P/checkfine_$k.json ]; then                    # kept from an earlier attempt on the same VM
    nice -n 19 python $f --name chk $A --check-fine --out "$W/c_$k" > "$W/cf_$k" 2>&1
    grep CHECKFINE "$W/cf_$k" | sed 's/^CHECKFINE //' > $P/checkfine_$k.json
  fi
  nice -n 19 python $f --name e1 $A --epochs 1 --out "$W/$k" > $P/log_e1_$k.txt 2>&1
done
sha256sum train/exp/t46old/dualnet.py train/exp/t46/dualnet.py > $P/sha256_dualnet.txt
python - "$W" > $P/proof.json <<'PY'
import hashlib, json, sys
import torch
W, P = sys.argv[1], "out/t46/t47_proof"
h = lambda b: hashlib.sha256(b).hexdigest()[:16]
o, n = (json.load(open(f"{P}/checkfine_{k}.json")) for k in ("old", "new"))
r = {"checkfine_fields": len(o), "checkfine_identical": o == n}
for f in ("e1_val_scored.npy", "e1_val_h03at00.npy", "e1_test_scored.npy"):
    a_, b_ = (open(f"{W}/{k}/{f}", "rb").read() for k in ("old", "new"))
    r[f] = {"old": h(a_), "new": h(b_), "identical": a_ == b_}
so, sn = (torch.load(f"{W}/{k}/e1.pt") for k in ("old", "new"))
r["state_dict_identical"] = so.keys() == sn.keys() and all(torch.equal(so[k], sn[k]) for k in so)
jo, jn = (json.load(open(f"{W}/{k}/e1.json")) for k in ("old", "new"))
r["val_score_old_new"] = [jo.get("val_score"), jn.get("val_score")]
r["minutes_old_new"] = [jo.pop("minutes"), jn.pop("minutes")]
jo["args"].pop("out"); jn["args"].pop("out")
r["json_identical_minus_minutes_and_out"] = jo == jn
r["new_files"] = sorted(__import__("os").listdir(f"{W}/new"))
r["ALL_IDENTICAL"] = all([r["checkfine_identical"], r["state_dict_identical"], r["json_identical_minus_minutes_and_out"],
                          *(r[f]["identical"] for f in ("e1_val_scored.npy", "e1_val_h03at00.npy", "e1_test_scored.npy"))])
print(json.dumps(r, indent=1))
PY
cat $P/proof.json
echo PROOFDONE
