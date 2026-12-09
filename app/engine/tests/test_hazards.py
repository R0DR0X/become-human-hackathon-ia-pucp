"""Umbrales y bordes de nivel (config.PELIGROS), y que la tabla del README sea la misma de config."""
import os

import numpy as np

from app.engine import config as K
from app.engine import hazards as Hz
from app.engine import outputs as O


def campos(T_C=10.0, HR=60.0, VIENTO=1.0):
    T, H, W = np.broadcast_arrays(np.asarray(T_C, np.float32), np.asarray(HR, np.float32), np.asarray(VIENTO, np.float32))
    return {"T_C": T, "HR": H, "VIENTO": W}


def lv(k, **kw):
    return Hz.nivel(campos(**kw), K.PELIGROS[k]["niveles"]).tolist()


def test_helada_bordes():
    T = [2.01, 2.0, 0.01, 0.0, -2.99, -3.0, -10.0]
    assert lv("helada", T_C=T) == [0, 1, 1, 2, 2, 3, 3]


def test_viento_bordes_beaufort():
    W = [7.99, 8.0, 10.79, 10.8, 13.89, 13.9, 25.0]
    assert lv("viento", VIENTO=W) == [0, 1, 1, 2, 2, 3, 3]


def test_aire_seco_bordes():
    H = [40.0, 39.99, 30.0, 29.99, 20.0, 19.99, 5.0]
    assert lv("aire_seco", HR=H) == [0, 1, 1, 2, 2, 3, 3]


def test_incendio_combina_humedad_y_viento():
    HR = [45, 39.9, 39.9, 30.0, 29.9, 29.9, 29.9, 29.9, 30.0]
    W = [20, 2.99, 3.0, 9.0, 0.0, 5.99, 6.0, 8.3, 8.3]
    assert lv("incendio", HR=HR, VIENTO=W) == [0, 0, 1, 1, 1, 1, 2, 3, 1]


def test_nivel_es_el_mas_alto_y_uint8():
    out = Hz.nivel(campos(T_C=np.full((3, 70, 35), -5.0)), K.PELIGROS["helada"]["niveles"])
    assert out.dtype == np.uint8 and out.shape == (3, 70, 35) and (out == 3).all()


def test_campos_desde_salida_del_modelo():
    P = np.array([[50.0, 273.15, 3.0, 4.0]], np.float32)
    f = Hz.campos(P)
    assert abs(float(f["T_C"][0])) < 1e-4 and abs(float(f["VIENTO"][0]) - 5.0) < 1e-6 and float(f["HR"][0]) == 50.0
    # wind from the south (blowing north, V > 0) is 180 degrees
    assert round(float(Hz.wind_dir_deg(np.float32(0.0), np.float32(5.0)))) == 180


def test_todos_los_umbrales_tienen_fuente():
    for k, p in K.PELIGROS.items():
        assert set(p["fuente"]) == {1, 2, 3}, k
        assert set(p["niveles"]) == {1, 2, 3}, k
        assert k in K.ACCIONES and set(K.ACCIONES[k]) == {1, 2, 3}, k


def test_readme_muestra_la_tabla_de_config():
    readme = open(os.path.join(os.path.dirname(__file__), "..", "README.md"), encoding="utf-8").read()
    for k in K.PELIGROS:
        assert O.umbrales_texto(k) in readme, f"README no tiene los umbrales actuales de {k}: {O.umbrales_texto(k)}"
