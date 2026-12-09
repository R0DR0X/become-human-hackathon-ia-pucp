import { CACHE_NINGUNO } from "./config.ts";

export const JSON_CT = "application/json; charset=utf-8";

/** Respuesta JSON; por defecto sin caché (errores, POST). */
export function json(data: unknown, status = 200, cache: string = CACHE_NINGUNO, extra?: Record<string, string>): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": JSON_CT, "Cache-Control": cache, ...extra },
  });
}

/** Cuerpo JSON ya serializado (texto o stream desde KV), sin volver a parsearlo. */
export function jsonCrudo(body: ReadableStream | string | null, cache: string, status = 200): Response {
  return new Response(body, { status, headers: { "Content-Type": JSON_CT, "Cache-Control": cache } });
}

export function error(status: number, mensaje: string, extra?: Record<string, unknown>, headers?: Record<string, string>): Response {
  return json({ ok: false, error: mensaje, ...extra }, status, CACHE_NINGUNO, headers);
}

export function metodoNoPermitido(permitidos: string): Response {
  return error(405, `Método no permitido; usa ${permitidos}`, undefined, { Allow: permitidos });
}

export class CuerpoDemasiadoGrande extends Error {
  readonly bytes: number;
  constructor(bytes: number) {
    super(`el cuerpo pesa más de ${bytes} bytes`);
    this.bytes = bytes;
  }
}

/**
 * Lee el cuerpo como bytes, sin pasar de `max` (`bytes >= max` lanza CuerpoDemasiadoGrande).
 * Mira primero Content-Length y luego cuenta mientras lee, por si no viene o miente.
 */
export async function leerCuerpo(request: Request, max: number): Promise<Uint8Array> {
  const cl = request.headers.get("Content-Length");
  if (cl !== null && /^\d+$/.test(cl) && Number(cl) >= max) throw new CuerpoDemasiadoGrande(max);
  if (request.body === null) return new Uint8Array(0);
  const reader = request.body.getReader();
  const partes: Uint8Array[] = [];
  let total = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    total += value.byteLength;
    if (total >= max) {
      await reader.cancel();
      throw new CuerpoDemasiadoGrande(max);
    }
    partes.push(value);
  }
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of partes) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

/** UTF-8 estricto: lanza TypeError si los bytes no son UTF-8 válido. */
export function decodificarUtf8(bytes: Uint8Array): string {
  return new TextDecoder("utf-8", { fatal: true, ignoreBOM: false }).decode(bytes);
}

/**
 * Comparación de secretos en tiempo constante: compara los SHA-256 (mismo largo siempre, no filtra el largo)
 * con crypto.subtle.timingSafeEqual en Workers, o con un XOR sin cortocircuito donde no existe (tests en Node).
 */
export async function igualSeguro(dado: string, esperado: string): Promise<boolean> {
  const enc = new TextEncoder();
  const [a, b] = await Promise.all([
    crypto.subtle.digest("SHA-256", enc.encode(dado)),
    crypto.subtle.digest("SHA-256", enc.encode(esperado)),
  ]);
  const subtle = crypto.subtle as SubtleCrypto & { timingSafeEqual?: (x: ArrayBuffer, y: ArrayBuffer) => boolean };
  if (typeof subtle.timingSafeEqual === "function") return subtle.timingSafeEqual(a, b);
  const x = new Uint8Array(a);
  const y = new Uint8Array(b);
  let diff = 0;
  for (let i = 0; i < x.length; i++) diff |= (x[i] ?? 0) ^ (y[i] ?? 0);
  return diff === 0;
}

/** Log estructurado (Workers Logs indexa los campos del JSON). */
export function log(evento: string, datos: Record<string, unknown> = {}): void {
  console.log(JSON.stringify({ evento, ...datos }));
}

export function logError(evento: string, e: unknown, datos: Record<string, unknown> = {}): void {
  console.error(JSON.stringify({ evento, error: e instanceof Error ? e.message : String(e), ...datos }));
}
