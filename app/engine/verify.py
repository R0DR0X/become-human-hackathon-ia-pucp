"""Checks that the product engine runs OUR competition model: on the competition test GFS (data/test.npz) the
engine's U-Net members, FBn3 and 00 UTC model must reproduce the stored test predictions of the training runs
(train/exp/out/<member>_test.npy, train/exp/out/fam2/FBn3_full_test.npy, all float16) and the refit 00 UTC model.

  python -m app.engine verificar [--miembros 20]
"""
import json, time
import numpy as np

from . import config as K
from . import model as M

OUT = K.ROOT / "train" / "exp" / "out"


def _diff(P, ref):
    """Max |difference| per variable and the share of values equal after float16 rounding (stored files are fp16)."""
    ref = ref.astype(np.float32)
    ok = np.isfinite(ref)
    dif = np.abs(P.astype(np.float32) - ref)
    eq = (P.astype(np.float16).astype(np.float32) == ref)
    return {"max_abs": [round(float(dif[..., v][ok[..., v]].max()), 4) for v in range(4)],
            "share_equal_fp16": round(float(eq[ok].mean()), 5)}


def verify(members=None, threads=2, horas=None, log=print):
    """horas: compare only the first `horas` test hours (the input keeps LAG_MAX more hours of lag context)."""
    te = np.load(K.ROOT / "data" / "test.npz")
    X, t = te["X"].astype(np.float32), te["times"].astype(str)
    n = len(t) if not horas else min(len(t), int(horas))
    X, t = X[:n + K.LAG_MAX], t[:n + K.LAG_MAX]
    cut = lambda a: a[:n]
    grid = M.Grid()
    res = {"test_hours": n, "members": {}}
    t0 = time.time()
    mem = M.select_members(members)
    for m in mem:
        ref = OUT / f"{m['name']}_test.npy"
        P, _ = M.predict_unets(X, t, grid, [m], threads=threads, log=lambda *_: None)
        res["members"][m["name"]] = _diff(cut(P), cut(np.load(ref))) if ref.exists() else "reference file missing"
        log(f"{m['name']}: {res['members'][m['name']]}")
    res["unets_seconds"] = round(time.time() - t0, 1)
    ref = OUT / "fam2" / "FBn3_full_test.npy"
    Fb = M.predict_fbn3(X, t, grid)
    if ref.exists():
        R = np.load(ref).astype(np.float32); R[..., 0] = np.clip(R[..., 0], 0, 100)
        res["fbn3"] = _diff(cut(Fb), cut(R))
    log(f"FBn3: {res.get('fbn3')}")
    import h00 as H
    from common import gfs_to_wrf, hours
    H0, m00 = M.predict_h00(X, t, grid)
    if (OUT / "t25" / "h00_full.npz").exists():
        m2 = H.load_h00(str(OUT / "t25" / "h00_full.npz"))
        R = H.predict_h00(m2, X[m00], gfs_to_wrf(X, grid.d)[m00])
        res["h00_vs_t25_refit"] = round(float(np.abs(H0 - R).max()), 6)
    log(f"h00: {res.get('h00_vs_t25_refit')}")
    worst = max(max(v["max_abs"]) for v in res["members"].values() if isinstance(v, dict))
    res["worst_member_max_abs"] = worst
    return res


if __name__ == "__main__":
    print(json.dumps(verify(), indent=1))
