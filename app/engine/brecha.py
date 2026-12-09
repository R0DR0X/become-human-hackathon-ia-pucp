"""Brecha entre el modelo del producto y el análogo de C15a en las validaciones V1 (junio) y VM (mayo).

Usa las predicciones de validación ya guardadas (train/exp/out, git-ignored) con los mismos miembros que
train/exp/t29/t29_eval.py: ens = t8_eval.BASE[fold], FBn3 = fam_eval.member("FBn3", fold), zoo8 = out/t29/zoo8_<fold>,
modelo de 00 UTC = out/t25/H00_<fold>_val.npy, α de C13h/C15a. GLtau30 se reajusta aquí con el código del motor
(model.fit_gltau30 sobre las filas de entrenamiento del fold, ~20 s) para tenerlo a TODAS las horas; a las horas
evaluadas se compara con out/t29/m_GLtau30_<fold>.npy (float16). Las mezclas usan train/nb/bh_repro.assemble y la
métrica oficial (common.score, horas evaluadas). Nada se ajusta en las validaciones.

  python -m app.engine brecha        # escribe app/engine/brecha_c15a.json
"""
import json, os, sys
import numpy as np

from . import config as K
from . import model as M  # noqa: F401  (sets sys.path for train/common.py)

OUTD = K.ROOT / "train" / "exp" / "out"
for _p in (K.ROOT / "train" / "exp", K.ROOT / "train" / "exp" / "fam2", K.ROOT / "train" / "nb",
           K.ROOT / "train" / "exp" / "t29"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "brecha_c15a.json")
T29_C15A = {"V1": 0.49308, "VM": 0.44189}           # train/exp/out/t29/t29_eval.json (rounded)
T33_GLTAU30 = {"V1": 0.48792, "VM": 0.44215}        # T33, read-only from m_GLtau30_<fold>.npy (L71)


def _clipped(p):
    P = np.load(p).astype(np.float32)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def comparar_f16(P, ref):
    """Max |P − ref| per variable (raw and after rounding P to float16) and the share equal after rounding."""
    a, b = P.astype(np.float64), ref.astype(np.float64)
    a16 = P.astype(np.float16).astype(np.float64)
    return {"max_abs": np.abs(a - b).max((0, 1, 2)).round(6).tolist(),
            "max_abs_tras_f16": np.abs(a16 - b).max((0, 1, 2)).round(6).tolist(),
            "fraccion_igual_f16": round(float((a16 == b).mean()), 6)}


def gltau30_fold(ctx, fold, grid, log=print):
    """GLtau30 fitted on the fold's training rows with the engine code, predicted at every validation hour."""
    tri, va = ctx.rows(fold)
    coef = M.fit_gltau30(ctx, tri, log=log)
    d = ctx.d
    return M.predict_gltau30(d["Xtr"], d["ttr"], grid, coef=coef, rows=va)


def evaluar(log=print):
    from common import load, splits, score, hours, C
    from t8_eval import BASE, mean_of
    from fam_eval import member
    from bh_repro import assemble
    from app.engine.model import combine
    import zoo
    d = load()
    ctx = zoo.Context(d)
    grid = M.Grid()
    t, Y = d["ttr"], d["Ytr"]
    al = np.array(K.ALPHA00)
    res = {"folds": {}}
    prod = f"producto_0.60ens_0.40{K.RIDGES[0]}"
    for fold in ("V1", "VM"):
        tr, va = splits(t)[fold]
        tv, Yv = t[va], Y[va]
        ens, fb = mean_of(BASE[fold]), member("FBn3", fold)[0]
        gl = gltau30_fold(ctx, fold, grid, log=log)
        zoo8 = _clipped(OUTD / "t29" / f"zoo8_{fold}.npy")
        H0 = np.load(OUTD / "t25" / f"H00_{fold}_val.npy").astype(np.float32)
        m0 = hours(tv) == 0
        ms = hours(tv) % 3 == 0
        ref = OUTD / "t29" / f"m_GLtau30_{fold}.npy"
        chk = comparar_f16(gl[ms], np.load(ref)[ms]) if ref.exists() else "falta " + str(ref)
        rows = {}

        def add(name, Ps, w):
            Q = assemble(Ps, w, H0[m0], tv, al)
            s, r = score(Q, Yv, tv)
            rows[name] = {"score": round(s, 5), "r_RH_T_U_V": [round(float(r[v]) / C[i], 4) for i, v in enumerate(r)]}
            return Q

        Qc = add("C15a_analog", [ens, zoo8], [0.60, 0.40])
        Qp = add(prod, [ens, gl], [K.PESO_UNET, K.PESO_RIDGE])
        Qf = add("alternativa_0.60ens_0.40FBn3", [ens, fb], [K.PESO_UNET, K.PESO_RIDGE])
        for w in (0.80, 0.70, 0.50):
            add(f"sensibilidad_{w:.2f}ens_{1 - w:.2f}GLtau30", [ens, gl], [w, 1 - w])
        add("solo_ens_con_h00", [ens], [1.0])
        # per-day paired comparison (scored hours) product vs C15a analog
        days = np.array([k[:8] for k in tv])
        ud = np.unique(days)

        def peor(Qa):
            n = 0
            for dd in ud:
                m = ms & (days == dd)
                sc = 1 - (np.sqrt(((Qc[m] - Yv[m]) ** 2).mean((0, 1, 2))) / C).mean()
                sp = 1 - (np.sqrt(((Qa[m] - Yv[m]) ** 2).mean((0, 1, 2))) / C).mean()
                n += int(sp < sc)
            return f"{n}/{len(ud)}"

        # the product blends every hour: its score on all hours (not the official metric, informative)
        tod = lambda R: round(float(1 - (np.sqrt(((combine(ens, R, H0[m0], m0).astype(np.float64) - Yv) ** 2)
                                               .mean((0, 1, 2))) / C).mean()), 5)
        sp, sf, sc0 = rows[prod]["score"], rows["alternativa_0.60ens_0.40FBn3"]["score"], rows["C15a_analog"]["score"]
        res["folds"][fold] = {"filas": rows,
                              "brecha_producto_menos_C15a": round(sp - sc0, 5),
                              "brecha_FBn3_menos_C15a": round(sf - sc0, 5),
                              "dias_producto_peor": peor(Qp), "dias_FBn3_peor": peor(Qf),
                              "producto_todas_las_horas": tod(gl), "FBn3_todas_las_horas": tod(fb),
                              "check_C15a_vs_t29_eval": round(sc0 - T29_C15A[fold], 5),
                              "check_producto_vs_T33": round(sp - T33_GLTAU30[fold], 5),
                              "gltau30_vs_t29_horas_evaluadas": chk,
                              "miembros_ens": len(BASE[fold])}
        log(fold, json.dumps(res["folds"][fold]))
        del ens, fb, gl, zoo8, H0, Qc, Qp, Qf
    F = res["folds"]
    res["resumen"] = {"ridge": K.RIDGES[0],
                      "brecha_V1": F["V1"]["brecha_producto_menos_C15a"],
                      "brecha_VM": F["VM"]["brecha_producto_menos_C15a"],
                      "producto_V1": F["V1"]["filas"][prod]["score"],
                      "producto_VM": F["VM"]["filas"][prod]["score"],
                      "C15a_analogo_V1": F["V1"]["filas"]["C15a_analog"]["score"],
                      "C15a_analogo_VM": F["VM"]["filas"]["C15a_analog"]["score"],
                      "brecha_FBn3_V1": F["V1"]["brecha_FBn3_menos_C15a"],
                      "brecha_FBn3_VM": F["VM"]["brecha_FBn3_menos_C15a"],
                      "nota": "métrica oficial, horas evaluadas (00, 03, …, 21 UTC); C15a en Kaggle público = 0.51077"}
    with open(DEST, "w") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
    return res
