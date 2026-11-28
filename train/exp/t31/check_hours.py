"""T31 check: fitting a zoo member at every hour (zoo.SCORED = range(24), as zoo_oof.py does) leaves its scored-hour
predictions unchanged.  Fits the given cheap members on the V1 fold rows, predicting June + test (zoo_oof's held-out
fit), and compares the June scored rows with T29's out/t29/m_<name>_V1.npy (float16) after float16 rounding; also
checks that the unscored hours are now finite.

  OPENBLAS_NUM_THREADS=1 python train/exp/t31/check_hours.py HLf_lag0 GLtau30
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "t29"), os.path.join(HERE, "..", "..")]
import numpy as np
import zoo
from common import splits

ctx = zoo.Context()
zoo.SCORED = tuple(range(24))
tr = np.flatnonzero(splits(ctx.d["ttr"])["V1"][0])
pri = np.setdiff1d(np.arange(len(ctx.t)), tr)
va = np.flatnonzero(splits(ctx.d["ttr"])["V1"][1])
pos = np.searchsorted(pri, va)
sc = ctx.hh[va] % 3 == 0
res = {}
for n in sys.argv[1:]:
    P = zoo.member(ctx, tr, pri, **zoo.ZOO[n])
    ref = np.load(f"{zoo.OUT}/t29/m_{n}_V1.npy")
    a16 = P[pos][sc].astype(np.float16)
    res[n] = {"scored_f16_equal_frac": float((a16 == ref[sc]).mean()),
              "scored_max_abs_after_f16": float(np.abs(a16.astype(np.float32) - ref[sc].astype(np.float32)).max()),
              "all_hours_finite": bool(np.isfinite(P).all()), "ref_unscored_nan": bool(np.isnan(ref[~sc]).all())}
print(json.dumps(res, indent=1))
