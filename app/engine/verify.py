"""Checks that the product engine runs OUR competition model: on the competition test GFS (data/test.npz) the
engine's U-Net members, FBn3 and 00 UTC model must reproduce the stored test predictions of the training runs
(train/exp/out/<member>_test.npy, train/exp/out/fam2/FBn3_full_test.npy, all float16) and the refit 00 UTC model.

  python -m app.engine verificar [--miembros 20]
  python -m app.engine verificar-gltau30      # GLtau30 guardado vs zoo.py → app/engine/verificacion_gltau30.json
"""
import json, os, sys, tempfile, time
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


DEST_GL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verificacion_gltau30.json")


def verify_gltau30(coef_path=K.GLTAU30_COEF, log=print):
    """GLtau30 through the STORED-coefficient path (save → npz → predict_gltau30) against train/exp/t29:
      V1 / VM : coefficients fitted on the fold's training rows, written to a temporary npz, loaded and predicted on
                the validation rows; compared with out/t29/m_GLtau30_<fold>.npy (float16) at the scored hours;
      full    : models/gltau30_full_coef.npz on the competition test vs a fresh zoo.member refit (the C15a code), and
                a fresh engine refit vs the stored file (determinism).
    Also the unscored hours: the stored model predicts all 24 h (finite, RH in [0, 100])."""
    from .brecha import comparar_f16
    sys.path.insert(0, str(K.ROOT / "train" / "exp" / "t29"))
    import zoo
    t0 = time.time()
    ctx = zoo.Context()
    grid = M.Grid()
    d = ctx.d
    res = {"folds": {}}
    with tempfile.TemporaryDirectory() as tmp:
        for fold in ("V1", "VM"):
            tri, va = ctx.rows(fold)
            path = M.save_gltau30(M.fit_gltau30(ctx, tri, log=log), os.path.join(tmp, f"gl_{fold}.npz"))
            P = M.predict_gltau30(d["Xtr"], d["ttr"], grid, coef=path, rows=va)
            ms = np.isin(ctx.hh[va], zoo.SCORED)
            ref = np.load(OUT / "t29" / f"m_GLtau30_{fold}.npy")
            res["folds"][fold] = dict(comparar_f16(P[ms], ref[ms]), horas_evaluadas=int(ms.sum()),
                                      horas_no_evaluadas=int((~ms).sum()),
                                      todas_finitas=bool(np.isfinite(P).all()),
                                      HR_en_rango=bool((P[..., 0] >= 0).all() and (P[..., 0] <= 100).all()))
            log(fold, res["folds"][fold])
    tri, pri = ctx.rows("full")
    R = zoo.member(ctx, tri, pri, **zoo.ZOO["GLtau30"])
    P = M.predict_gltau30(d["Xte"], d["tte"], grid, coef=coef_path)
    ms = np.isin(ctx.hh[pri], zoo.SCORED)
    res["full_test_vs_zoo_member"] = dict(comparar_f16(P[ms], R[ms].astype(np.float16)),
                                          max_abs_float32=np.abs(P[ms].astype(np.float64) - R[ms]).max((0, 1, 2))
                                          .round(7).tolist(), horas=int(len(pri)), todas_finitas=bool(np.isfinite(P).all()))
    z = np.load(coef_path)
    f = M.fit_gltau30(ctx, tri, log=log)
    res["refit_vs_guardado"] = {"W_max_abs": float(np.abs(f["W"] - z["W"]).max()),
                                "b_max_abs": float(np.abs(f["b"] - z["b"]).max()),
                                "mu_sd_iguales": bool((f["mu"] == z["mu"]).all() and (f["sd"] == z["sd"]).all())}
    res["archivo"] = {"ruta": os.path.relpath(coef_path, K.ROOT), "MB": round(os.path.getsize(coef_path) / 1e6, 2),
                      "n_fit": int(z["n_fit"]), "fit_times": z["fit_times"].astype(str).tolist()}
    res["segundos"] = round(time.time() - t0, 1)
    with open(DEST_GL, "w") as fh:
        json.dump(res, fh, indent=1)
    return res


if __name__ == "__main__":
    print(json.dumps(verify(), indent=1))
