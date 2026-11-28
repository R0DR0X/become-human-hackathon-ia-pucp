"""De punta a punta: GFS → modelo de la competencia → niveles por celda y hora → lugares → JSON web + boletines."""
import json, os, resource, time

import numpy as np

from . import boletin as B
from . import config as K
from . import hazards as Hz
from . import model as M
from . import outputs as O
from . import places as Pl

BRECHA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "brecha_c15a.json")


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def modelo_info(run_info):
    r = run_info.get("ridge", K.RIDGE)
    info = {"descripcion": f"{K.PESO_UNET:.2f} · promedio de U-Nets + {K.PESO_RIDGE:.2f} · {r} a todas las horas; "
                           "a las 00 UTC α · modelo de 00 UTC + (1 − α) · mezcla (α de C15a); HR recortada a [0, 100]",
            "analogo_de": f"C15a (Kaggle público 0.51077) con {r} en lugar del zoo8 completo",
            "ridge": r,
            "pesos": {"unet": K.PESO_UNET, r.lower(): K.PESO_RIDGE},
            "alpha00": dict(zip(("RH", "T", "U", "V"), [round(a, 4) for a in K.ALPHA00])),
            "miembros_unet": run_info["miembros_unet"]}
    if os.path.exists(BRECHA):
        b = json.load(open(BRECHA)).get("resumen") or {}
        if b.get("ridge") == r:                       # the measured gap belongs to the ridge that ran
            info["brecha_c15a"] = b
    return info


def correr(X, times, i0, i1, fuente, salida=None, miembros=None, hilos=2, con_campos=False, log=print):
    """Run the engine on GFS X/times (with lag context) and write the outputs for rows [i0, i1)."""
    t0 = time.time()
    salida = str(salida or K.SALIDAS)
    os.makedirs(os.path.join(salida, "boletines"), exist_ok=True)
    grid = M.Grid()
    P, run_info = M.run_model(X, times, grid, miembros, threads=hilos, log=log)
    P, tw = P[i0:i1], np.asarray(times)[i0:i1]
    f = Hz.campos(P)
    lv = Hz.niveles(f)
    tabla = Pl.tabla_lugares(grid)
    lugares = Pl.productos_lugares(f, lv, tw, tabla)
    grilla = B.resumen_grilla(lv, tw)
    doc = O.build_json(tw, lv, f, grid, lugares, modelo_info(run_info), fuente, con_campos=con_campos)
    doc["resumen_grilla"] = grilla
    doc["ventana_quema_grilla"] = O.encode_array(Hz.horas_quema(f, lv, tw).any(0), "uint8")
    files = {"json": O.write_json(doc, os.path.join(salida, "pronostico.json"))}
    emitido = Hz.hora_local(tw[0])
    textos = {q["id"]: B.boletin_lugar(q, emitido) for q in lugares}
    textos["autoridades"] = B.boletin_autoridades(lugares, grilla, emitido)
    for k, txt in textos.items():
        with open(os.path.join(salida, "boletines", f"{k}.txt"), "w", encoding="utf-8") as fh:
            fh.write(txt + "\n")
    with open(os.path.join(salida, "boletines.json"), "w", encoding="utf-8") as fh:
        json.dump({"emitido_local": emitido.strftime("%Y-%m-%dT%H:00"), "textos": textos}, fh, ensure_ascii=False, indent=1)
    files["boletines"] = os.path.join(salida, "boletines.json")
    res = {"horas": len(tw), "desde_utc": str(tw[0]), "hasta_utc": str(tw[-1]), "segundos_total": round(time.time() - t0, 1),
           "modelo": run_info["segundos"], "max_rss_mb": round(rss_mb()), "archivos": files,
           "bytes_json": os.path.getsize(files["json"])}
    with open(os.path.join(salida, "corrida.json"), "w") as fh:
        json.dump(dict(res, fuente=fuente, miembros=run_info["miembros_unet"],
                       segundos_por_miembro=run_info["segundos_por_miembro"]), fh, indent=1)
    return res
