"""Build pseudo-labels as the EQUAL-weight mean of model predictions (no weights fitted on labels).

V1 teacher (models trained without June) -> pseudo-labels for June:
  python train/exp/make_pseudo.py --kind val --models B_lag5_bias E_lag7_bias ... --out train/exp/pseudo/pseudoV1_val.npy
Full teacher -> pseudo-labels for the test period:
  python train/exp/make_pseudo.py --kind test --models F64_s0 ... --out train/exp/pseudo/pseudo_test.npy
"""
import argparse, json, os
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--kind", choices=["val", "test"], required=True)
p.add_argument("--models", nargs="+", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
if a.kind == "val":
    for n in a.models:  # the teacher must not have seen the validation labels
        split = json.load(open(f"{D}/{n}.json"))["args"]["split"]
        assert split == "V1", f"{n} was trained with split={split}"
P = np.mean([np.load(f"{D}/{n}_{a.kind}.npy").astype(np.float32) for n in a.models], 0)
P[..., 0] = np.clip(P[..., 0], 0, 100)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
np.save(a.out, P.astype(np.float16))
json.dump({"kind": a.kind, "models": a.models}, open(a.out.replace(".npy", ".json"), "w"), indent=1)
print(a.out, P.shape)
