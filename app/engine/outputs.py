"""JSON para la web (esquema `pronostico-3km` versión 1) y su validación. Ver app/engine/README.md."""
import base64, json, zlib
from datetime import datetime, timezone

import numpy as np

from . import config as K

ESQUEMA, VERSION = "pronostico-3km", 1
DTYPES = {"uint8", "int16"}


def encode_array(a, dtype="uint8", escala=None):
    """C-order array -> {'codificacion': 'zlib+base64', 'dtype', 'forma', ['escala'], 'datos'}.
    With escala, values are stored as round(a / escala) and decoded as stored * escala."""
    assert dtype in DTYPES, dtype
    x = np.asarray(a, np.float64) / escala if escala else np.asarray(a)
    info = np.iinfo(dtype)
    x = np.clip(np.round(x), info.min, info.max).astype(dtype)
    o = {"codificacion": "zlib+base64", "dtype": dtype, "forma": list(x.shape),
         "datos": base64.b64encode(zlib.compress(np.ascontiguousarray(x).tobytes(), 9)).decode("ascii")}
    if escala:
        o["escala"] = escala
    return o


def decode_array(o):
    """Inverse of encode_array (float64 when 'escala' is present, else the stored integer dtype)."""
    assert o["codificacion"] == "zlib+base64" and o["dtype"] in DTYPES, o.get("codificacion")
    x = np.frombuffer(zlib.decompress(base64.b64decode(o["datos"])), dtype=o["dtype"]).reshape(o["forma"])
    return x * o["escala"] if "escala" in o else x


def iso_local(t):
    from .hazards import hora_local
    return hora_local(t).strftime("%Y-%m-%dT%H:00") + f"{K.UTC_OFFSET_H:+03d}:00"


def build_json(times, lv, f, grid, lugares, modelo, fuente, con_campos=False, generado=None):
    """Assemble the web JSON (dict). lv: {hazard: (H,70,35) uint8}; f: fields (H,70,35)."""
    gen = generado or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    doc = {
        "esquema": ESQUEMA, "version": VERSION, "generado_utc": gen,
        "fuente": fuente, "modelo": modelo,
        "grilla": {"filas": int(grid.dem.shape[0]), "columnas": int(grid.dem.shape[1]), "fila0": "sur",
                   "columna0": "oeste", "resolucion_km": 3,
                   "lat": [round(float(x), 4) for x in grid.wlat], "lon": [round(float(x), 4) for x in grid.wlon],
                   "elevacion_m": encode_array(grid.dem, "int16")},
        "horas_utc": [str(t) for t in times], "horas_local": [iso_local(t) for t in times],
        "niveles": {str(k): v for k, v in K.NIVELES.items()},
        "peligros": {k: {"nombre": p["nombre"], "umbrales": umbrales_texto(k), "fuente": {str(a): b for a, b in p["fuente"].items()},
                         "niveles_grilla": encode_array(lv[k], "uint8"),
                         "max_nivel_por_hora": [int(x) for x in lv[k].reshape(len(times), -1).max(1)]}
                     for k, p in K.PELIGROS.items()},
        "ventana_quema_regla": {k: v for k, v in K.VENTANA_QUEMA.items()},
        "lugares": lugares,
    }
    if con_campos:
        doc["campos"] = {"T_C": encode_array(f["T_C"], "int16", 0.1), "HR": encode_array(f["HR"], "int16", 0.1),
                         "U": encode_array(f["U"], "int16", 0.01), "V": encode_array(f["V"], "int16", 0.01)}
    return doc


def umbrales_texto(k):
    """Plain text of one hazard's thresholds, e.g. 'nivel 1: T_C <= 2; nivel 2: ...'."""
    p = K.PELIGROS[k]
    parts = []
    for lv in sorted(p["niveles"]):
        cl = [" y ".join(f"{c} {op} {v:g}" for c, op, v in clause) for clause in p["niveles"][lv]]
        parts.append(f"nivel {lv}: " + " o ".join(cl))
    return "; ".join(parts)


def validate(doc):
    """Structural check of the web JSON; raises AssertionError with the first problem. Returns the hour count."""
    for k in ("esquema", "version", "generado_utc", "fuente", "modelo", "grilla", "horas_utc", "horas_local",
              "niveles", "peligros", "lugares"):
        assert k in doc, f"falta '{k}'"
    assert doc["esquema"] == ESQUEMA and doc["version"] == VERSION, (doc["esquema"], doc["version"])
    H = len(doc["horas_utc"])
    assert H > 0 and len(doc["horas_local"]) == H
    g = doc["grilla"]
    R, Cc = g["filas"], g["columnas"]
    assert len(g["lat"]) == R and len(g["lon"]) == Cc and decode_array(g["elevacion_m"]).shape == (R, Cc)
    assert set(doc["peligros"]) == set(K.PELIGROS), sorted(doc["peligros"])
    for k, p in doc["peligros"].items():
        a = decode_array(p["niveles_grilla"])
        assert a.shape == (H, R, Cc) and a.dtype == np.uint8 and a.max(initial=0) <= 3, (k, a.shape)
        assert len(p["max_nivel_por_hora"]) == H
    for q in doc["lugares"]:
        for k in ("id", "nombre", "lat", "lon", "fila", "columna", "elevacion_m", "horario", "dias"):
            assert k in q, f"lugar sin '{k}'"
        for c in ("T_C", "HR", "viento_ms", "viento_dir_deg"):
            assert len(q["horario"][c]) == H, (q["id"], c)
        assert set(q["horario"]["niveles"]) == set(K.PELIGROS)
        for d in q["dias"]:
            assert set(d["peor"]) == set(K.PELIGROS) and all(0 <= v["nivel"] <= 3 for v in d["peor"].values())
    if "campos" in doc:
        for c, o in doc["campos"].items():
            assert decode_array(o).shape == (H, R, Cc), c
    return H


def write_json(doc, path):
    validate(doc)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, separators=(",", ":"))
    return path


def read_json(path):
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    validate(doc)
    return doc
