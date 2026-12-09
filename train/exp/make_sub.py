"""Write a Kaggle submission from the EQUAL-weight mean of full-data model test predictions.

  python train/exp/make_sub.py --models F64_s0 F64_s1 ... --out /tmp/sub_ens.csv
  python train/exp/make_sub.py --models ... --probe RH --out /tmp/probe_RH.csv   # only RH from the model, the rest from sample_submission
No weights or constants are fitted on labels or on the leaderboard.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import pandas as pd
from common import find, write_submission, VARS

p = argparse.ArgumentParser()
p.add_argument("--models", nargs="+", required=True)
p.add_argument("--out", required=True)
p.add_argument("--probe", choices=VARS, default=None)
a = p.parse_args()
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
for n in a.models:  # only models trained on the full training period
    split = json.load(open(f"{D}/{n}.json"))["args"]["split"]
    assert split == "full", f"{n} was trained with split={split}"
P = None
for n in a.models:  # accumulate one model at a time to bound memory
    x = np.load(f"{D}/{n}_test.npy").astype(np.float32)
    P = x if P is None else P + x
P /= len(a.models)
P[..., 0] = np.clip(P[..., 0], 0, 100)
te = np.load(find("test.npz"))["times"].astype(str)
sub = write_submission(P, te, a.out)
if a.probe:
    s = pd.read_csv(find("sample_submission.csv"))
    assert (s.id == sub.id).all()
    s[a.probe] = sub[a.probe]
    s.to_csv(a.out, index=False)
print(a.out, len(a.models), "models", "probe=" + str(a.probe), P.mean((0, 1, 2)).round(2))
