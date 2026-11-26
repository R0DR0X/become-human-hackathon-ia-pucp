"""Fit per-variable blend weights on validation predictions, apply them to test predictions, write a submission.

Usage: python train/exp/blend.py --val A_v1 B_v1 --test A_full B_full --out submission.csv
Each name maps to train/exp/out/{name}_val.npy / {name}_test.npy. --test defaults to the --val names.
Weights are non-negative and sum to 1 per variable (fit on scored hours of the V1 split).
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from scipy.optimize import nnls
from common import find, splits, scored, score, VARS, write_submission

p = argparse.ArgumentParser()
p.add_argument("--val", nargs="+", required=True)
p.add_argument("--test", nargs="+")
p.add_argument("--split", default="V1")
p.add_argument("--out", default="submission.csv")
a = p.parse_args()
test_names = a.test or a.val
assert len(test_names) == len(a.val)
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")

tr = np.load(find("train.npz"), mmap_mode="r")
t = tr["times"].astype(str)
_, va = splits(t)[a.split]
Y = np.asarray(tr["Y"][np.where(va)[0]], dtype=np.float32)
tv = t[va]
m = scored(tv)

V = [np.load(f"{D}/{n}_val.npy").astype(np.float32) for n in a.val]
for n, P in zip(a.val, V):
    print(f"{n:16s} {score(P, Y, tv)[0]:.4f}")
W = np.zeros((len(V), 4))
for k in range(4):
    A = np.stack([P[m, ..., k].ravel() for P in V], 1)
    w, _ = nnls(A, Y[m, ..., k].ravel())
    W[:, k] = w / w.sum() if w.sum() > 0 else 1 / len(V)
blend = sum(W[i][None, None, None, :] * V[i] for i in range(len(V)))
print("weights:\n", {v: dict(zip(a.val, W[:, k].round(3))) for k, v in enumerate(VARS)})
print(f"{'BLEND':16s} {score(blend, Y, tv)}")

te = np.load(find("test.npz"))["times"].astype(str)
T = sum(W[i][None, None, None, :] * np.load(f"{D}/{n}_test.npy").astype(np.float32) for i, n in enumerate(test_names))
T[..., 0] = np.clip(T[..., 0], 0, 100)
write_submission(T, te, a.out)
print("wrote", a.out)
