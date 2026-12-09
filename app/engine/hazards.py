"""Niveles de peligro 0–3 por celda y hora con los umbrales de config.PELIGROS, y la ventana de quema."""
from datetime import datetime, timedelta

import numpy as np

from . import config as K

OPS = {"<": np.less, "<=": np.less_equal, ">": np.greater, ">=": np.greater_equal}


def campos(P):
    """Fields the thresholds read, from model output P (..., 4) = RH %, T K, U, V m/s."""
    U, V = P[..., 2].astype(np.float32), P[..., 3].astype(np.float32)
    return {"HR": P[..., 0].astype(np.float32), "T_C": (P[..., 1] - 273.15).astype(np.float32),
            "VIENTO": np.sqrt(U ** 2 + V ** 2), "U": U, "V": V}


def wind_dir_deg(U, V):
    """Meteorological direction the wind blows FROM, degrees (0 = north, 90 = east)."""
    return (np.degrees(np.arctan2(-U, -V)) + 360.0) % 360.0


def nivel(f, regla):
    """Level 0..3 (uint8) of the fields f for one hazard rule {level: [clause, ...]}; clause = [(field, op, value)]."""
    shape = np.shape(next(iter(f.values())))
    out = np.zeros(shape, np.uint8)
    for lv in sorted(regla):
        hit = np.zeros(shape, bool)
        for clause in regla[lv]:
            c = np.ones(shape, bool)
            for campo, op, val in clause:
                x = np.asarray(f[campo])
                c &= OPS[op](x, np.asarray(val, x.dtype))      # threshold in the field's dtype: 13.9 vs float32
            hit |= c
        out[hit] = np.maximum(out[hit], lv)
    return out


def niveles(f, peligros=None):
    """{hazard: uint8 levels} for every hazard in config.PELIGROS."""
    peligros = peligros or K.PELIGROS
    return {k: nivel(f, p["niveles"]) for k, p in peligros.items()}


def hora_local(t_utc):
    """'YYYYMMDDHH' UTC -> datetime in Peru local time (naive)."""
    return datetime.strptime(str(t_utc), "%Y%m%d%H") + timedelta(hours=K.UTC_OFFSET_H)


def horas_quema(f, lv, times, cfg=None):
    """Boolean per hour (same leading shape as the fields): hour is safer for burning (config.VENTANA_QUEMA)."""
    cfg = cfg or K.VENTANA_QUEMA
    hl = np.array([hora_local(t).hour for t in times])
    dia = (hl >= cfg["hora_local_desde"]) & (hl <= cfg["hora_local_hasta"])
    dia = dia.reshape((-1,) + (1,) * (np.ndim(f["HR"]) - 1))
    return (dia & (lv["incendio"] == 0) & (lv["viento"] == 0) & (f["VIENTO"] < cfg["viento_max_ms"])
            & (f["HR"] >= cfg["hr_min"]))


def ventanas(ok, times, min_horas=None):
    """Runs of consecutive OK hours (1-D) of at least min_horas, grouped by local date:
    {'YYYY-MM-DD': [('HH:00', 'HH:00'), ...]} with end = the hour after the last OK hour."""
    min_horas = K.VENTANA_QUEMA["min_horas"] if min_horas is None else min_horas
    out, i, n = {}, 0, len(ok)
    loc = [hora_local(t) for t in times]
    while i < n:
        if not ok[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and ok[j + 1] and loc[j + 1] - loc[j] == timedelta(hours=1) and loc[j + 1].date() == loc[i].date():
            j += 1
        if j - i + 1 >= min_horas:
            fin = loc[j] + timedelta(hours=1)
            out.setdefault(loc[i].strftime("%Y-%m-%d"), []).append((loc[i].strftime("%H:00"), fin.strftime("%H:00")))
        i = j + 1
    return out
