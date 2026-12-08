// Lógica pura (sin DOM) de la vista del productor: dónde está la persona (celda de 3 km, lugar más cercano) y cómo
// le va a ir hoy, esta noche y mañana (una tarjeta por peligro, la de mayor riesgo primero).
import { PELIGROS } from "./niveles.js";
import { leerHora, diaRelativo } from "./tiempo.js";

const pasoMedio = (v) => (v.length > 1 ? Math.abs((v[v.length - 1] - v[0]) / (v.length - 1)) / 2 : 0.0135);

function indiceMasCercano(v, x) {
  let mejor = 0;
  for (let i = 1; i < v.length; i++) if (Math.abs(v[i] - x) < Math.abs(v[mejor] - x)) mejor = i;
  return mejor;
}

/** Celda de la grilla que contiene (lat, lon), o null si cae fuera (fuera de cobertura). Fila 0 = sur. */
export function celdaMasCercana(grilla, lat, lon) {
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) return null;
  const { lat: la, lon: lo } = grilla;
  const mLat = pasoMedio(la), mLon = pasoMedio(lo);
  const la0 = Math.min(la[0], la[la.length - 1]), la1 = Math.max(la[0], la[la.length - 1]);
  const lo0 = Math.min(lo[0], lo[lo.length - 1]), lo1 = Math.max(lo[0], lo[lo.length - 1]);
  if (lat < la0 - mLat || lat > la1 + mLat || lon < lo0 - mLon || lon > lo1 + mLon) return null;
  return { fila: indiceMasCercano(la, lat), columna: indiceMasCercano(lo, lon) };
}

/** Distancia en km (haversine). */
export function distanciaKm(lat1, lon1, lat2, lon2) {
  const r = Math.PI / 180;
  const a = Math.sin(((lat2 - lat1) * r) / 2) ** 2 +
    Math.cos(lat1 * r) * Math.cos(lat2 * r) * Math.sin(((lon2 - lon1) * r) / 2) ** 2;
  return 2 * 6371 * Math.asin(Math.sqrt(a));
}

/** El lugar con nombre más cercano y a cuántos km está. */
export function lugarMasCercano(lugares, lat, lon) {
  let mejor = null;
  for (const l of lugares) {
    const km = distanciaKm(lat, lon, l.lat, l.lon);
    if (!mejor || km < mejor.km) mejor = { lugar: l, km };
  }
  return mejor;
}

/** Niveles horarios por peligro de una celda, a partir de las grillas decodificadas {peligro: {datos, forma}}. */
export function nivelesCelda(grillas, fila, columna) {
  const out = {};
  for (const p of PELIGROS) {
    const g = grillas[p];
    if (!g) continue;
    const [H, F, C] = g.forma;
    const serie = new Array(H);
    for (let h = 0; h < H; h++) serie[h] = g.datos[h * F * C + fila * C + columna];
    out[p] = serie;
  }
  return out;
}

function sumarDias(fecha, n) {
  const [y, m, d] = fecha.split("-").map(Number);
  return new Date(Date.UTC(y, m - 1, d + n)).toISOString().slice(0, 10);
}

const mayus = (s) => s.charAt(0).toUpperCase() + s.slice(1);

/** Índice de la hora en curso (o 0 si el pronóstico empieza después; o 0 si ya pasó todo: datos viejos). */
export function indiceAhora(horasLocal, ahoraMs) {
  const i = horasLocal.findIndex((iso) => Date.parse(iso) + 3600_000 > ahoraMs);
  return i < 0 ? 0 : i;
}

/**
 * Hasta 3 tramos desde la hora actual: de día (06–18) y de noche (18–06), con su título ("Hoy", "Esta noche",
 * "Mañana", "Esta madrugada"…). Cada tramo: {clave, titulo, desde, hasta} (índices, `hasta` excluido).
 */
export function periodos(horasLocal, hoy, desde = 0, max = 3) {
  const out = [];
  for (let i = desde; i < horasLocal.length; i++) {
    const t = leerHora(horasLocal[i]);
    const noche = t.hora >= 18 || t.hora < 6;
    const fecha = t.hora < 6 ? sumarDias(t.fecha, -1) : t.fecha;
    const clave = `${noche ? "n" : "d"}:${fecha}`;
    const ultimo = out[out.length - 1];
    if (ultimo && ultimo.clave === clave) { ultimo.hasta = i + 1; continue; }
    if (out.length === max) break;
    out.push({ clave, titulo: tituloPeriodo(noche, fecha, hoy), noche, fecha, desde: i, hasta: i + 1 });
  }
  return out;
}

function tituloPeriodo(noche, fecha, hoy) {
  if (!noche) return mayus(diaRelativo(fecha, hoy));
  if (fecha === hoy) return "Esta noche";
  if (fecha === sumarDias(hoy, -1)) return "Esta madrugada";
  if (fecha === sumarDias(hoy, 1)) return "Mañana en la noche";
  return `Noche del ${diaRelativo(fecha, hoy).replace(/^el /, "")}`;
}

/**
 * Una tarjeta por peligro para el tramo: nivel máximo y la primera hora en que llega a él. Ordenadas por nivel
 * (mayor primero) y, a igual nivel, en el orden helada, incendio, viento, aire seco.
 */
export function tarjetas(niveles, periodo, horasLocal) {
  return PELIGROS.filter((p) => niveles[p]).map((p) => {
    let nivel = 0, indice = periodo.desde;
    for (let i = periodo.desde; i < periodo.hasta; i++) {
      const n = niveles[p][i] ?? 0;
      if (n > nivel) { nivel = n; indice = i; }
    }
    return { peligro: p, nivel: Math.min(3, nivel), hora: leerHora(horasLocal[indice]).hhmm };
  }).sort((a, b) => b.nivel - a.nivel || PELIGROS.indexOf(a.peligro) - PELIGROS.indexOf(b.peligro));
}

/** Celular peruano → "+519XXXXXXXX" o null (misma regla que el Worker, cloudflare/src/sms.ts). */
export function normalizarTelefono(entrada) {
  if (typeof entrada !== "string" || entrada.length > 30) return null;
  let s = entrada.replace(/[\s\-.()]/g, "");
  if (s.startsWith("+")) s = s.slice(1);
  else if (s.startsWith("00")) s = s.slice(2);
  if (s.length === 11 && s.startsWith("51")) s = s.slice(2);
  return /^9\d{8}$/.test(s) ? `+51${s}` : null;
}

/** Búsqueda sin tildes ni mayúsculas ("catac" encuentra "Cátac"). */
export function normalizarBusqueda(s) {
  return s.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase().trim();
}
