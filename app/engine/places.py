"""Lugares con nombre: píxel más cercano, serie horaria, peor nivel por día y ventana de quema."""
import numpy as np

from . import config as K
from . import hazards as Hz


def tabla_lugares(grid, lugares=None):
    """[{id, nombre, lat, lon, fila, columna, elevacion_m}] with the nearest 3 km pixel and its DEM elevation."""
    out = []
    for pid, nombre, lat, lon in (lugares or K.LUGARES):
        assert grid.wlat.min() <= lat <= grid.wlat.max() and grid.wlon.min() <= lon <= grid.wlon.max(), \
            f"{nombre} está fuera de la grilla WRF"
        i, j = grid.nearest(lat, lon)
        out.append({"id": pid, "nombre": nombre, "lat": lat, "lon": lon, "fila": i, "columna": j,
                    "lat_pixel": round(float(grid.wlat[i]), 4), "lon_pixel": round(float(grid.wlon[j]), 4),
                    "elevacion_m": int(round(float(grid.dem[i, j])))})
    return out


def resumen_dias(serie, niveles, times):
    """Worst level per local day and hazard, with the hour and the day's extreme value; plus the burn window.
    serie: {campo: (H,)} fields at the place; niveles: {hazard: (H,) uint8}."""
    loc = [Hz.hora_local(t) for t in times]
    fechas = sorted({d.strftime("%Y-%m-%d") for d in loc})
    ok = Hz.horas_quema(serie, niveles, times)
    win = Hz.ventanas(ok, times)
    dias = []
    for fe in fechas:
        m = np.array([d.strftime("%Y-%m-%d") == fe for d in loc])
        ii = np.flatnonzero(m)
        peor = {}
        for k in K.PELIGROS:
            lv = niveles[k][ii]
            campo, modo = K.EXTREMO_DIA[k]
            v = np.asarray(serie[campo][ii], np.float64)
            je = int(v.argmin() if modo == "min" else v.argmax())
            jw = int(np.flatnonzero(lv == lv.max())[0]) if lv.max() > 0 else je
            peor[k] = {"nivel": int(lv.max()), "hora_local": loc[ii[jw]].strftime("%H:00"),
                       "valor": round(float(v[je]), 1), "campo": campo, "hora_valor": loc[ii[je]].strftime("%H:00")}
        cfg = K.VENTANA_QUEMA
        de_dia = sum(cfg["hora_local_desde"] <= loc[i].hour <= cfg["hora_local_hasta"] for i in ii)
        dias.append({"fecha": fe, "horas": int(m.sum()), "peor": peor,
                     "ventana_quema": [list(w) for w in win.get(fe, [])],
                     "horas_quema": int(ok[ii].sum()), "horas_de_dia": int(de_dia)})
    return dias


def productos_lugares(f, lv, times, tabla):
    """Per place: hourly values and levels plus the daily summary."""
    out = []
    for p in tabla:
        i, j = p["fila"], p["columna"]
        serie = {k: f[k][:, i, j].astype(np.float64) for k in ("HR", "T_C", "VIENTO", "U", "V")}
        nv = {k: lv[k][:, i, j] for k in K.PELIGROS}
        q = dict(p)
        q["horario"] = {"T_C": np.round(serie["T_C"], 1).tolist(), "HR": np.round(serie["HR"], 0).astype(int).tolist(),
                        "viento_ms": np.round(serie["VIENTO"], 1).tolist(),
                        "viento_dir_deg": np.round(Hz.wind_dir_deg(serie["U"], serie["V"])).astype(int).tolist(),
                        "niveles": {k: nv[k].astype(int).tolist() for k in K.PELIGROS}}
        q["dias"] = resumen_dias(serie, nv, times)
        out.append(q)
    return out
