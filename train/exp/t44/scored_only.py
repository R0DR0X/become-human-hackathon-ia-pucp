"""T44, runs ON the Colab VM after each unet.py run: keep only the scored hours (00, 03, ..., 21 UTC) of the run's
float16 validation predictions, values unchanged, as <run>_val_scored.npy (the full 24-hour file is not downloaded).

  python train/exp/t44/scored_only.py out/t44/<run name>          (cwd /content/bh)
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np
from common import find, splits, hours

run = sys.argv[1]
split = json.load(open(run + ".json"))["args"]["split"]
t = np.load(find("train.npz"))["times"].astype(str)
va = splits(t)[split][1]
ms = hours(t[va]) % 3 == 0
P = np.load(run + "_val.npy")
assert P.dtype == np.float16 and P.shape == (int(va.sum()), 70, 35, 4), (P.dtype, P.shape)
np.save(run + "_val_scored.npy", np.ascontiguousarray(P[ms]))
print("scored-only", run, P.shape, "->", int(ms.sum()), "rows", flush=True)
