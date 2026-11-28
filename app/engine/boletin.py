"""Boletín diario en español, corto y llano, listo para un bot de Telegram o WhatsApp (texto plano)."""
import math
from datetime import datetime

import numpy as np

from . import config as K
from . import hazards as Hz

DIAS = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]
PIE = "Modelo 3 km sobre el GFS de Open-Meteo. No pronostica lluvia: para lluvias y huaicos mira SENAMHI."


def num(x, dec=1):
    """Spanish decimal comma and a real minus sign: -1.25 -> '−1,3'."""
    s = f"{abs(x):.{dec}f}".replace(".", ",")
    return ("−" if round(x, dec) < 0 else "") + s


def etiqueta_dia(fecha, emitido):
    d = datetime.strptime(fecha, "%Y-%m-%d").date()
    dif = (d - emitido.date()).days
    pre = {0: "Hoy", 1: "Mañana"}.get(dif, DIAS[d.weekday()].capitalize())
    return f"{pre} {DIAS[d.weekday()]} {d.strftime('%d/%m')}" if dif in (0, 1) else f"{pre} {d.strftime('%d/%m')}"


def valor_txt(k, v):
    """Day extreme with its hour; HR is floored so that 'HR < 30 %' never prints as '30 %'."""
    c, val, h = v["campo"], v["valor"], v["hora_valor"]
    if c == "T_C":
        return f"mín. {num(val)} °C a las {h}"
    if c == "HR":
        return f"HR mín. {math.floor(val):d} % a las {h}"
    return f"máx. {num(val * 3.6, 0)} km/h a las {h}"


def boletin_lugar(q, emitido):
    """Text for one place (dict from places.productos_lugares)."""
    L = [f"{K.TITULO} · {q['nombre']} ({q['elevacion_m']:,} m)".replace(",", " "),
         f"Emitido {emitido.strftime('%d/%m %H:00')} (hora de Perú), próximas {sum(d['horas'] for d in q['dias'])} h."]
    peor_total = {k: 0 for k in K.PELIGROS}
    for d in q["dias"]:
        avisos = []
        for k, v in d["peor"].items():
            peor_total[k] = max(peor_total[k], v["nivel"])
            if v["nivel"] > 0:
                avisos.append(f"{K.PELIGROS[k]['nombre']} {K.NIVELES[v['nivel']].upper()} ({valor_txt(k, v)})")
        linea = f"{etiqueta_dia(d['fecha'], emitido)}: " + ("; ".join(avisos) if avisos else "sin avisos")
        if d["ventana_quema"]:
            linea += ". Quema más segura: " + ", ".join(f"{a}–{b}" for a, b in d["ventana_quema"])
        elif d.get("horas_de_dia", 1) > 0:
            linea += ". Sin hora segura para quemar"
        L.append(linea + ".")
    acc = [K.ACCIONES[k][n] for k, n in peor_total.items() if n > 0]
    L.append("Qué hacer: " + ("; ".join(acc) if acc else "nada especial, buen día") + ".")
    L.append(PIE)
    return "\n".join(L)


def resumen_grilla(lv, times):
    """Per hazard and local day: share of 3 km cells (%) whose worst level that day is ≥ 1, ≥ 2 and 3."""
    loc = np.array([Hz.hora_local(t).strftime("%Y-%m-%d") for t in times])
    out = {}
    for k, a in lv.items():
        out[k] = {}
        for fe in sorted(set(loc)):
            mx = a[loc == fe].max(0)
            out[k][fe] = {f">={n}": round(100 * float((mx >= n).mean()), 1) for n in (1, 2, 3)}
    return out


def boletin_autoridades(lugares, grilla, emitido):
    """Text for municipalities / civil defence: per hazard the places at level ≥ 1 (worst day) and the grid share."""
    L = [f"{K.TITULO} · Boletín para autoridades",
         f"Emitido {emitido.strftime('%d/%m %H:00')} (hora de Perú), próximas 72 h. "
         "Niveles: 1 moderado, 2 alto, 3 extremo."]
    urg = []
    for k, p in K.PELIGROS.items():
        filas = []
        for q in lugares:
            best = max(q["dias"], key=lambda d: (d["peor"][k]["nivel"], -q["dias"].index(d)))
            v = best["peor"][k]
            if v["nivel"] > 0:
                filas.append((v["nivel"], q["nombre"], best["fecha"], v))
        filas.sort(key=lambda r: (-r[0], r[1]))
        if not filas:
            L.append(f"{p['nombre']}: sin aviso en los {len(lugares)} lugares.")
        else:
            n = filas[0][0]
            top = [f"{nom} ({etiqueta_dia(fe, emitido)}, {valor_txt(k, v)})" for lvl, nom, fe, v in filas if lvl == n]

            extra = len(filas) - len(top)
            L.append(f"{p['nombre']}: {K.NIVELES[n].upper()} en " + ", ".join(top[:6])
                     + (f" y {len(top) - 6} más" if len(top) > 6 else "")
                     + (f"; nivel menor en {extra} lugar(es)" if extra else "") + ".")
            if n >= 2:
                urg.append(K.ACCIONES_AUTORIDAD[k])
        dias = grilla[k]
        fe, s = max(dias.items(), key=lambda it: (it[1][">=2"], it[1][">=1"]))
        if s[">=1"] > 0:
            L.append(f"  En la grilla de 3 km: {num(s['>=2'], 0)} % del territorio en alto o más y "
                     f"{num(s['>=1'], 0)} % con aviso ({etiqueta_dia(fe, emitido)}).")
    L.append("Acciones sugeridas: " + ("; ".join(urg) if urg else "ninguna urgente") + ".")
    L.append(PIE)
    return "\n".join(L)
