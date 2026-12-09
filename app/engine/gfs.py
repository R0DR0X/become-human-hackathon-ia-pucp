"""GFS de entrada: en vivo desde Open-Meteo (app/gfs_forecast.py) con caché en disco, o desde un npz (offline).

Límites del plan gratis de Open-Meteo (docstring de app/gfs_forecast.py): ~600 llamadas/min, 5 000/h, 10 000/día;
la grilla completa cuenta ~221 llamadas. El motor descarga como mucho una vez cada config.CACHE_MAX_EDAD_H = 3 h
(≤ 8 descargas/día ≈ 1 800 llamadas), nunca en cada pedido de un usuario: el resto del tiempo lee la caché.
Regla de la hackathon: el GFS en vivo es solo para el producto, nunca para entrenar ni para Kaggle.
"""
import json, os, time
from datetime import datetime, timedelta, timezone

import numpy as np

from . import config as K


def _check_consecutive(times):
    ts = [datetime.strptime(str(t), "%Y%m%d%H") for t in times]
    gaps = [a for a, b in zip(ts, ts[1:]) if b - a != timedelta(hours=1)]
    assert not gaps, f"el GFS tiene horas faltantes después de {gaps[0]:%Y%m%d%H}"


def gfs_en_vivo(horas=K.HORAS, cache_dir=None, max_edad_h=K.CACHE_MAX_EDAD_H, log=print, _fetch=None):
    """Latest GFS (X (H,17,13,4), times) with LAG_MAX past hours and enough future hours for `horas` + lags,
    read from the cache if it is younger than max_edad_h hours. Returns X, times, info."""
    cache_dir = cache_dir or (K.SALIDAS / "cache")
    os.makedirs(cache_dir, exist_ok=True)
    path, meta = os.path.join(cache_dir, "gfs_cache.npz"), os.path.join(cache_dir, "gfs_cache.json")
    now = time.time()
    if os.path.exists(path) and os.path.exists(meta):
        m = json.load(open(meta))
        edad_h = (now - m["descargado_epoch"]) / 3600
        if edad_h < max_edad_h:
            z = np.load(path)
            log(f"GFS desde la caché ({edad_h * 60:.0f} min de antigüedad, se renueva a las {max_edad_h:g} h)")
            return z["X"], z["times"].astype(str), dict(m, cache=True, edad_min=round(edad_h * 60))
    if _fetch is None:
        from app.gfs_forecast import get_gfs_forecast as _fetch
    pedir = horas + K.LAG_MAX + int(np.ceil(max_edad_h))        # cubre la ventana aunque la caché tenga 3 h
    t0 = time.time()
    X, t = _fetch(forecast_hours=pedir, past_hours=K.LAG_MAX, cache_path=None)
    X, t = np.asarray(X, np.float32), np.asarray(t).astype(str)
    _check_consecutive(t)
    np.savez_compressed(path, X=X, times=t)
    m = {"proveedor": "Open-Meteo gfs_global (app/gfs_forecast.py)", "descargado_utc":
         datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "descargado_epoch": now,
         "horas_pedidas": pedir, "horas_pasadas": K.LAG_MAX, "desde": str(t[0]), "hasta": str(t[-1]),
         "segundos_descarga": round(time.time() - t0, 1)}
    json.dump(m, open(meta, "w"), indent=1)
    log(f"GFS descargado: {t[0]}–{t[-1]} UTC ({len(t)} h, {m['segundos_descarga']} s)")
    return X, t, dict(m, cache=False)


def gfs_de_archivo(path, desde, horas=K.HORAS):
    """Offline input from an npz with X (H,17,13,4) and times (e.g. the competition test.npz): the rows from
    desde − LAG_MAX to desde + horas − 1 + LAG_MAX (whatever exists). Returns X, times, info."""
    z = np.load(path)
    X, t = z["X"].astype(np.float32), z["times"].astype(str)
    t0 = datetime.strptime(desde, "%Y%m%d%H")
    lo = (t0 - timedelta(hours=K.LAG_MAX)).strftime("%Y%m%d%H")
    hi = (t0 + timedelta(hours=horas - 1 + K.LAG_MAX)).strftime("%Y%m%d%H")
    m = (t >= lo) & (t <= hi)
    assert desde in set(t[m]), f"{desde} no está en {path}"
    X, t = X[m], t[m]
    _check_consecutive(t)
    return X, t, {"proveedor": f"archivo {os.path.basename(str(path))}", "desde": str(t[0]), "hasta": str(t[-1]),
                  "cache": False}


def ventana(times, desde=None, horas=K.HORAS):
    """Index range [i0, i1) of the output window: from `desde` (or the current UTC hour) for `horas` hours."""
    desde = desde or datetime.now(timezone.utc).strftime("%Y%m%d%H")
    i0 = int(np.searchsorted(np.asarray(times), desde))
    assert i0 < len(times), f"el GFS termina antes de {desde}"
    return i0, min(i0 + horas, len(times))
