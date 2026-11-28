"""Ventana de quema: de día (07–16 h local), sin aviso de incendio ni de viento, viento < 4 m/s, HR ≥ 40 %, ≥ 2 h."""
from datetime import datetime, timedelta

import numpy as np

from app.engine import hazards as Hz


def horas_utc(desde_local, n):
    """UTC 'YYYYMMDDHH' for n hours starting at the given local time (Peru = UTC−5)."""
    t0 = datetime.strptime(desde_local, "%Y%m%d%H") + timedelta(hours=5)
    return np.array([(t0 + timedelta(hours=i)).strftime("%Y%m%d%H") for i in range(n)])


def serie(n, HR=60.0, VIENTO=2.0):
    return {"HR": np.full(n, HR, np.float32), "T_C": np.full(n, 10.0, np.float32), "VIENTO": np.full(n, VIENTO, np.float32)}


def ok_y_ventanas(f, t):
    lv = Hz.niveles(f)
    ok = Hz.horas_quema(f, lv, t)
    return ok, Hz.ventanas(ok, t)


def test_buen_dia_toda_la_franja_diurna():
    t = horas_utc("2026120100", 24)
    ok, w = ok_y_ventanas(serie(24), t)
    assert ok.sum() == 10 and ok[7] and ok[16] and not ok[6] and not ok[17]
    assert w == {"2026-12-01": [("07:00", "17:00")]}


def test_aire_seco_o_viento_cortan_la_ventana():
    t = horas_utc("2026120100", 24)
    f = serie(24)
    f["HR"][10:13] = 39.9          # 10, 11, 12 h: aire seco (< 40 %)
    f["VIENTO"][15] = 4.0          # 15 h: viento ≥ 4 m/s (sin aviso, pero fuera de la ventana)
    ok, w = ok_y_ventanas(f, t)
    assert w == {"2026-12-01": [("07:00", "10:00"), ("13:00", "15:00")]}   # 16 h queda sola: < 2 h, no cuenta
    assert ok[16] and not ok[15]


def test_bordes_de_la_ventana_y_aviso_de_incendio():
    t = horas_utc("2026120100", 24)
    f = serie(24, HR=40.0, VIENTO=3.99)                       # justo en el borde: HR 40 % y viento < 4 m/s
    lv = Hz.niveles(f)
    assert (lv["incendio"] == 0).all() and (lv["viento"] == 0).all()
    assert Hz.horas_quema(f, lv, t)[7:17].all()
    f2 = serie(24, HR=39.0, VIENTO=3.0)                       # incendio nivel 1
    assert (Hz.niveles(f2)["incendio"] == 1).all()
    assert not Hz.horas_quema(f2, Hz.niveles(f2), t).any()
    lv3 = Hz.niveles(f)
    lv3["incendio"][:] = 1                                    # un aviso de incendio cierra la ventana aunque HR y viento pasen
    assert not Hz.horas_quema(f, lv3, t).any()
    lv4 = Hz.niveles(f)
    lv4["viento"][:] = 1
    assert not Hz.horas_quema(f, lv4, t).any()


def test_hora_suelta_no_es_ventana_y_dias_separados():
    t = horas_utc("2026120100", 48)
    f = serie(48, HR=20.0)                                     # todo seco
    f["HR"][9] = 60.0                                          # una sola hora buena el día 1
    f["HR"][24 + 8:24 + 11] = 60.0                             # 08–10 h el día 2
    _, w = ok_y_ventanas(f, t)
    assert w == {"2026-12-02": [("08:00", "11:00")]}


def test_funciona_en_la_grilla():
    t = horas_utc("2026120106", 4)
    f = {k: np.broadcast_to(v[:, None, None], (4, 70, 35)).copy() for k, v in serie(4).items()}
    ok = Hz.horas_quema(f, Hz.niveles(f), t)
    assert ok.shape == (4, 70, 35) and ok[1:].all() and not ok[0].any()
