// Boletín por SMS a partir de pronostico.json (esquema pronostico-3km v1): el peor peligro de las próximas 24 h
// para un lugar con nombre o una celda de 3 km, con una sola acción concreta. Solo se envía si hay al menos un
// nivel 1 (moderado); sin peligro no se manda nada (ahorra el cupo de SMS y no acostumbra a ignorar los avisos).
import { ACCIONES_SMS, NIVELES_SMS, PELIGROS, PELIGROS_SMS, VENTANA_SMS_H, type Peligro } from "./config.ts";
import { textoSms } from "./sms.ts";

export interface Grilla {
  lat: number[];
  lon: number[];
}

export interface LugarPron {
  id: string;
  nombre: string;
  lat: number;
  lon: number;
  horario: { niveles: Record<string, number[]> };
}

export interface ArregloCodificado {
  codificacion: string;
  forma: number[];
  datos: string;
}

export interface Pronostico {
  generado_utc: string;
  horas_utc: string[];
  horas_local: string[];
  grilla: Grilla;
  lugares: LugarPron[];
  peligros: Record<string, { niveles_grilla?: ArregloCodificado }>;
}

/** A quién se le avisa: un lugar con nombre, o la celda de 3 km de su ubicación (con el lugar más cercano). */
export type Objetivo = { tipo: "lugar"; id: string } | { tipo: "celda"; fila: number; columna: number; cerca: string };

export interface PeorAviso {
  peligro: Peligro;
  nivel: number;
  indice: number;
}

// ---------------------------------------------------------------- grilla

function pasoMedio(v: number[]): number {
  return v.length > 1 ? Math.abs((v[v.length - 1]! - v[0]!) / (v.length - 1)) / 2 : 0.0135;
}

function indiceMasCercano(v: number[], x: number): number {
  let mejor = 0;
  for (let i = 1; i < v.length; i++) if (Math.abs(v[i]! - x) < Math.abs(v[mejor]! - x)) mejor = i;
  return mejor;
}

/** Celda de 3 km que contiene (lat, lon), o null si cae fuera de la grilla (fuera de cobertura). */
export function celdaMasCercana(g: Grilla, lat: number, lon: number): { fila: number; columna: number } | null {
  if (!Number.isFinite(lat) || !Number.isFinite(lon) || g.lat.length === 0 || g.lon.length === 0) return null;
  const mLat = pasoMedio(g.lat);
  const mLon = pasoMedio(g.lon);
  const [la0, la1] = [Math.min(g.lat[0]!, g.lat.at(-1)!), Math.max(g.lat[0]!, g.lat.at(-1)!)];
  const [lo0, lo1] = [Math.min(g.lon[0]!, g.lon.at(-1)!), Math.max(g.lon[0]!, g.lon.at(-1)!)];
  if (lat < la0 - mLat || lat > la1 + mLat || lon < lo0 - mLon || lon > lo1 + mLon) return null;
  return { fila: indiceMasCercano(g.lat, lat), columna: indiceMasCercano(g.lon, lon) };
}

/** Lugar con nombre más cercano (distancia plana con corrección por latitud). */
export function lugarMasCercano(lugares: LugarPron[], lat: number, lon: number): LugarPron | null {
  const k = Math.cos((lat * Math.PI) / 180);
  let mejor: LugarPron | null = null;
  let dMejor = Infinity;
  for (const l of lugares) {
    const d = (l.lat - lat) ** 2 + ((l.lon - lon) * k) ** 2;
    if (d < dMejor) [mejor, dMejor] = [l, d];
  }
  return mejor;
}

function base64ABytes(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

/** Decodifica un arreglo uint8 "zlib+base64" (formato "deflate" de DecompressionStream). */
export async function decodificarUint8(arr: ArregloCodificado): Promise<Uint8Array> {
  if (arr.codificacion !== "zlib+base64") throw new Error(`codificación no soportada: ${arr.codificacion}`);
  const flujo = new Blob([base64ABytes(arr.datos)]).stream().pipeThrough(new DecompressionStream("deflate"));
  return new Uint8Array(await new Response(flujo).arrayBuffer());
}

/** Grillas de niveles por peligro (H × filas × columnas), decodificadas una sola vez por corrida. */
export async function decodificarGrillas(p: Pronostico): Promise<Partial<Record<Peligro, Uint8Array>>> {
  const out: Partial<Record<Peligro, Uint8Array>> = {};
  for (const peligro of PELIGROS) {
    const arr = p.peligros[peligro]?.niveles_grilla;
    if (arr) out[peligro] = await decodificarUint8(arr);
  }
  return out;
}

// ---------------------------------------------------------------- niveles y mensaje

/** Serie horaria de niveles por peligro para el objetivo; null si el lugar ya no está en el pronóstico. */
export function nivelesDe(
  p: Pronostico,
  o: Objetivo,
  grillas: Partial<Record<Peligro, Uint8Array>>,
): { nombre: string; niveles: Partial<Record<Peligro, number[]>> } | null {
  if (o.tipo === "lugar") {
    const l = p.lugares.find((x) => x.id === o.id);
    return l ? { nombre: l.nombre, niveles: l.horario.niveles as Partial<Record<Peligro, number[]>> } : null;
  }
  const filas = p.grilla.lat.length;
  const columnas = p.grilla.lon.length;
  if (o.fila < 0 || o.fila >= filas || o.columna < 0 || o.columna >= columnas) return null;
  const niveles: Partial<Record<Peligro, number[]>> = {};
  for (const peligro of PELIGROS) {
    const g = grillas[peligro];
    if (!g) continue;
    niveles[peligro] = p.horas_utc.map((_, h) => g[h * filas * columnas + o.fila * columnas + o.columna] ?? 0);
  }
  return { nombre: `tu zona (cerca de ${o.cerca})`, niveles };
}

/** "2026112819" → ms UTC. */
function horaUtcMs(s: string): number {
  return Date.UTC(Number(s.slice(0, 4)), Number(s.slice(4, 6)) - 1, Number(s.slice(6, 8)), Number(s.slice(8, 10)));
}

/** Índices de las próximas `VENTANA_SMS_H` horas desde `ahoraMs` (incluye la hora en curso). */
export function ventana(p: Pronostico, ahoraMs: number): { desde: number; hasta: number } {
  let desde = p.horas_utc.findIndex((h) => horaUtcMs(h) + 3600_000 > ahoraMs);
  if (desde < 0) desde = p.horas_utc.length;
  return { desde, hasta: Math.min(p.horas_utc.length, desde + VENTANA_SMS_H) };
}

/** El peor peligro en la ventana (empate: el orden de PELIGROS), con la primera hora en que llega a ese nivel. */
export function peorAviso(niveles: Partial<Record<Peligro, number[]>>, desde: number, hasta: number): PeorAviso | null {
  let peor: PeorAviso | null = null;
  for (const peligro of PELIGROS) {
    const serie = niveles[peligro];
    if (!serie) continue;
    for (let i = desde; i < hasta; i++) {
      const n = serie[i] ?? 0;
      if (n > (peor?.nivel ?? 0)) peor = { peligro, nivel: Math.min(3, n), indice: i };
    }
  }
  return peor;
}

const DIAS = ["dom", "lun", "mar", "mie", "jue", "vie", "sab"];

/** "2026-12-08T04:00-05:00" → "mar 8, 04:00" */
export function cuando(horaLocal: string): string {
  const [y, m, d] = horaLocal.slice(0, 10).split("-").map(Number);
  const dia = DIAS[new Date(Date.UTC(y!, m! - 1, d!)).getUTCDay()];
  return `${dia} ${d}, ${horaLocal.slice(11, 16)}`;
}

const mayus = (s: string): string => s.charAt(0).toUpperCase() + s.slice(1);

/** Texto del SMS (≤ SMS_MAX_CHARS, GSM-7) para un aviso; `urlBaja` sin "https://". */
export function mensajeAviso(nombre: string, a: PeorAviso, horaLocal: string, urlBaja: string): string {
  const titulo = `${PELIGROS_SMS[a.peligro]} ${NIVELES_SMS[a.nivel]}`.toUpperCase();
  const accion = mayus(ACCIONES_SMS[a.peligro][a.nivel] ?? "");
  return textoSms(`Nina Alerta: ${titulo} (nivel ${a.nivel} de 3) en ${nombre} desde ${cuando(horaLocal)}. ${accion}. BAJA en ${urlBaja}`);
}

export function mensajeBienvenida(nombre: string, urlBaja: string): string {
  return textoSms(
    `Nina Alerta: listo, te avisaremos por SMS a las 6 am cuando haya helada, riesgo de incendio, viento fuerte o aire muy seco en ${nombre}. BAJA en ${urlBaja}`,
  );
}

/** Mensaje del día para un objetivo, o null si no hay peligro (nivel 0) o el objetivo ya no existe. */
export function mensajeDelDia(
  p: Pronostico,
  o: Objetivo,
  grillas: Partial<Record<Peligro, Uint8Array>>,
  ahoraMs: number,
  urlBaja: string,
): { texto: string; aviso: PeorAviso } | { texto: null; motivo: "sin_peligro" | "objetivo_desconocido" } {
  const datos = nivelesDe(p, o, grillas);
  if (!datos) return { texto: null, motivo: "objetivo_desconocido" };
  const { desde, hasta } = ventana(p, ahoraMs);
  const a = peorAviso(datos.niveles, desde, hasta);
  if (!a) return { texto: null, motivo: "sin_peligro" };
  return { texto: mensajeAviso(datos.nombre, a, p.horas_local[a.indice] ?? "", urlBaja), aviso: a };
}
