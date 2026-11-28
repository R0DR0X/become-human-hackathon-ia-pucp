// Carga del pronóstico (API del Worker, con respaldo estático) y decodificación de arreglos "zlib+base64".
// Esquema: pronostico-3km v1 (app/engine/README.md). Las grillas son H × 70 × 35 en orden C; fila 0 = sur,
// columna 0 = oeste. zlib = formato "deflate" de DecompressionStream (no "deflate-raw").

import { CONFIG } from "./config.js";

export class SinDescompresion extends Error {
  constructor() {
    super("Este navegador no tiene DecompressionStream: no puede abrir las grillas del mapa.");
    this.name = "SinDescompresion";
  }
}

export function puedeDescomprimir() {
  return typeof globalThis.DecompressionStream === "function";
}

function base64ABytes(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

async function inflar(bytes) {
  if (!puedeDescomprimir()) throw new SinDescompresion();
  const flujo = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
  return new Uint8Array(await new Response(flujo).arrayBuffer());
}

/** Decodifica {codificacion, dtype, forma, [escala], datos} → {datos: Uint8Array|Int16Array, forma, escala}. */
export async function decodificarArreglo(arr) {
  if (!arr || arr.codificacion !== "zlib+base64") throw new Error(`codificación no soportada: ${arr && arr.codificacion}`);
  if (arr.dtype !== "uint8" && arr.dtype !== "int16") throw new Error(`dtype no soportado: ${arr.dtype}`);
  const crudo = await inflar(base64ABytes(arr.datos));
  const n = arr.forma.reduce((a, b) => a * b, 1);
  let datos;
  if (arr.dtype === "uint8") {
    datos = crudo;
  } else {
    // int16 little-endian, leído con DataView para no depender del orden de bytes de la máquina
    const vista = new DataView(crudo.buffer, crudo.byteOffset, crudo.byteLength);
    datos = new Int16Array(crudo.byteLength >> 1);
    for (let i = 0; i < datos.length; i++) datos[i] = vista.getInt16(i * 2, true);
  }
  if (datos.length !== n) throw new Error(`la forma ${JSON.stringify(arr.forma)} no calza con ${datos.length} valores`);
  return { datos, forma: arr.forma.slice(), escala: arr.escala ?? null };
}

/** Valor en (hora, fila, columna) de un arreglo H × F × C, o (fila, columna) si es 2D (hora = null). */
export function valorCelda(arr, h, fila, columna) {
  const f = arr.forma.length;
  const filas = arr.forma[f - 2], columnas = arr.forma[f - 1];
  const base = f === 3 ? h * filas * columnas : 0;
  return arr.datos[base + fila * columnas + columna];
}

export function validarPronostico(d) {
  return !!d && d.esquema === "pronostico-3km" && d.version === 1 && Array.isArray(d.lugares) &&
    Array.isArray(d.horas_local) && !!d.peligros && !!d.grilla;
}

export function validarBoletines(d) {
  return !!d && !!d.textos && typeof d.textos === "object";
}

/** Prueba cada URL en orden. origen = "api" si respondió la primera, "respaldo" si una posterior. */
export async function cargarJson(urls, validar, fetchImpl = globalThis.fetch) {
  const errores = [];
  for (let i = 0; i < urls.length; i++) {
    try {
      const r = await fetchImpl(urls[i], { headers: { accept: "application/json" } });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const datos = await r.json();
      if (!validar(datos)) throw new Error("formato inesperado");
      return { datos, origen: i === 0 ? "api" : "respaldo", url: urls[i] };
    } catch (e) {
      errores.push(`${urls[i]}: ${e.message}`);
    }
  }
  throw new Error(`No se pudo cargar el pronóstico (${errores.join("; ")})`);
}

export function cargarPronostico(fetchImpl) {
  return cargarJson([CONFIG.api.pronostico, CONFIG.respaldo.pronostico], validarPronostico, fetchImpl);
}

export function cargarBoletines(fetchImpl) {
  return cargarJson([CONFIG.api.boletines, CONFIG.respaldo.boletines], validarBoletines, fetchImpl);
}
