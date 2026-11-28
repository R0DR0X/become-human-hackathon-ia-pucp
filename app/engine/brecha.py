"""Brecha entre el modelo del producto y el análogo de C15a en las validaciones V1 (junio) y VM (mayo).

Usa las predicciones de validación ya guardadas (train/exp/out, git-ignored) con los mismos miembros que
train/exp/t29/t29_eval.py: ens = t8_eval.BASE[fold], FBn3 = fam_eval.member("FBn3", fold), zoo8 = out/t29/zoo8_<fold>,
modelo de 00 UTC = out/t25/H00_<fold>_val.npy, α de C13h/C15a. Las mezclas usan train/nb/bh_repro.assemble y la
métrica oficial (common.score, horas evaluadas). Nada se ajusta en las validaciones.

  python -m app.engine brecha        # escribe app/engine/brecha_c15a.json
"""
import json, os, sys
import numpy as np

from . import config as K
from . import model as M  # noqa: F401  (sets sys.path for train/common.py)

OUTD = K.ROOT / "train" / "exp" / "out"
for _p in (K.ROOT / "train" / "exp", K.ROOT / "train" / "exp" / "fam2", K.ROOT / "train" / "nb"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "brecha_c15a.json")
T29_C15A = {"V1": 0.49308, "VM": 0.44189}           # train/exp/out/t29/t29_eval.json (rounded)


def _clipped(p):
    P = np.load(p).astype(np.float32)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def evaluar(log=print):
    from common import load, splits, score, hours, C
    from t8_eval import BASE, mean_of
    from fam_eval import member
    from bh_repro import assemble
    from app.engine.model import combine
    d = load()
    t, Y = d["ttr"], d["Ytr"]
    al = np.array(K.ALPHA00)
    res = {"folds": {}}
    for fold in ("V1", "VM"):
        tr, va = splits(t)[fold]
        tv, Yv = t[va], Y[va]
        ens, fb = mean_of(BASE[fold]), member("FBn3", fold)[0]
        zoo = _clipped(OUTD / "t29" / f"zoo8_{fold}.npy")
        H0 = np.load(OUTD / "t25" / f"H00_{fold}_val.npy").astype(np.float32)
        m0 = hours(tv) == 0
        rows = {}

        def add(name, Ps, w):
            Q = assemble(Ps, w, H0[m0], tv, al)
            s, r = score(Q, Yv, tv)
            rows[name] = {"score": round(s, 5), "r_RH_T_U_V": [round(float(r[v]) / C[i], 4) for i, v in enumerate(r)]}
            return Q

        Qc = add("C15a_analog", [ens, zoo], [0.60, 0.40])
        Qp = add("producto_0.60ens_0.40FBn3", [ens, fb], [K.PESO_UNET, K.PESO_FBN3])
        for w in (0.80, 0.70, 0.50):
            add(f"sensibilidad_{w:.2f}ens_{1 - w:.2f}FBn3", [ens, fb], [w, 1 - w])
        add("solo_ens_con_h00", [ens], [1.0])
        # per-day paired comparison (scored hours) product vs C15a analog
        days = np.array([k[:8] for k in tv])
        ms = hours(tv) % 3 == 0
        worse = 0
        ud = np.unique(days)
        for dd in ud:
            m = ms & (days == dd)
            sc = 1 - (np.sqrt(((Qc[m] - Yv[m]) ** 2).mean((0, 1, 2))) / C).mean()
            sp = 1 - (np.sqrt(((Qp[m] - Yv[m]) ** 2).mean((0, 1, 2))) / C).mean()
            worse += int(sp < sc)
        # the product blends every hour: its score on all hours (not the official metric, informative)
        P_all = combine(ens, fb, H0[m0], m0)
        s_all = 1 - (np.sqrt(((P_all.astype(np.float64) - Yv) ** 2).mean((0, 1, 2))) / C).mean()
        res["folds"][fold] = {"filas": rows, "brecha_producto_menos_C15a": round(rows["producto_0.60ens_0.40FBn3"]["score"]
                                                                                  - rows["C15a_analog"]["score"], 5),
                              "dias_producto_peor": f"{worse}/{len(ud)}",
                              "producto_todas_las_horas": round(float(s_all), 5),
                              "check_C15a_vs_t29_eval": round(rows["C15a_analog"]["score"] - T29_C15A[fold], 5),
                              "miembros_ens": len(BASE[fold])}
        log(fold, json.dumps(res["folds"][fold]))
        del ens, fb, zoo, H0, Qc, Qp, P_all
    g = {f: res["folds"][f]["brecha_producto_menos_C15a"] for f in ("V1", "VM")}
    res["resumen"] = {"brecha_V1": g["V1"], "brecha_VM": g["VM"],
                      "producto_V1": res["folds"]["V1"]["filas"]["producto_0.60ens_0.40FBn3"]["score"],
                      "producto_VM": res["folds"]["VM"]["filas"]["producto_0.60ens_0.40FBn3"]["score"],
                      "C15a_analogo_V1": res["folds"]["V1"]["filas"]["C15a_analog"]["score"],
                      "C15a_analogo_VM": res["folds"]["VM"]["filas"]["C15a_analog"]["score"],
                      "nota": "métrica oficial, horas evaluadas (00, 03, …, 21 UTC); C15a en Kaggle público = 0.51077"}
    with open(DEST, "w") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
    return res
