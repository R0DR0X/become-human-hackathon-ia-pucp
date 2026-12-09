// API de mismo origen para la web (app/web) y el motor (app/engine/publicar.py). Ver README.md, "API".
import { CACHE_LECTURA, ID_LUGAR_RE, MAX_PUBLICAR_BYTES } from "./config.ts";
import { CuerpoDemasiadoGrande, decodificarUtf8, error, igualSeguro, json, jsonCrudo, leerCuerpo, log, metodoNoPermitido } from "./http.ts";
import { darDeBaja, suscribir } from "./suscripcion.ts";
import type { Fetch } from "./sms.ts";
import { guardarPublicacion, leerBoletines, leerBoletinesTexto, leerPronosticoStream } from "./store.ts";
import { validarPublicacion } from "./validar.ts";

const SIN_PRONOSTICO = "Todavía no hay un pronóstico publicado: el motor (app/engine) aún no llamó a POST /api/publicar.";

export interface DepsApi {
  ahora: () => number;
  fetch: Fetch;
}

export async function manejarApi(request: Request, env: Env, url: URL, deps: DepsApi): Promise<Response> {
  const ruta = url.pathname;
  const lectura = request.method === "GET" || request.method === "HEAD";
  const cuerpo = (r: Response): Response => {
    if (request.method !== "HEAD") return r;
    if (r.body) void r.body.cancel();
    return new Response(null, { status: r.status, headers: r.headers });
  };

  if (ruta === "/api/publicar") {
    return request.method === "POST" ? publicar(request, env, deps) : metodoNoPermitido("POST");
  }
  if (ruta === "/api/suscribir") {
    return request.method === "POST" ? suscribir(request, env, deps) : metodoNoPermitido("POST");
  }
  if (ruta === "/api/baja") {
    return request.method === "POST" ? darDeBaja(request, env, deps) : metodoNoPermitido("POST");
  }
  if (ruta === "/api/pronostico") {
    if (!lectura) return metodoNoPermitido("GET, HEAD");
    const stream = await leerPronosticoStream(env.FORECAST);
    return cuerpo(stream ? jsonCrudo(stream, CACHE_LECTURA) : error(503, SIN_PRONOSTICO));
  }
  if (ruta === "/api/boletines") {
    if (!lectura) return metodoNoPermitido("GET, HEAD");
    const texto = await leerBoletinesTexto(env.FORECAST);
    return cuerpo(texto ? jsonCrudo(texto, CACHE_LECTURA) : error(503, SIN_PRONOSTICO));
  }
  const m = /^\/api\/boletin\/([^/]+)$/.exec(ruta);
  if (m) {
    if (!lectura) return metodoNoPermitido("GET, HEAD");
    let lugar: string;
    try {
      lugar = decodeURIComponent(m[1] ?? "").toLowerCase();
    } catch {
      return error(400, "Lugar inválido");
    }
    if (!ID_LUGAR_RE.test(lugar)) return error(400, "Lugar inválido (minúsculas, dígitos y _)");
    const b = await leerBoletines(env.FORECAST);
    if (!b) return cuerpo(error(503, SIN_PRONOSTICO));
    const texto = b.textos[lugar];
    if (texto === undefined) {
      return cuerpo(error(404, `No hay boletín para '${lugar}'`, { lugares: Object.keys(b.textos) }));
    }
    return cuerpo(json({ lugar, emitido_local: b.emitido_local, texto }, 200, CACHE_LECTURA));
  }
  return error(404, "Ruta de la API desconocida");
}

/** POST /api/publicar: Bearer PUBLISH_TOKEN → valida tamaño y forma → guarda en FORECAST. */
async function publicar(request: Request, env: Env, deps: DepsApi): Promise<Response> {
  const esperado = env.PUBLISH_TOKEN;
  if (!esperado) return error(503, "El Worker no tiene configurado el secreto PUBLISH_TOKEN");
  const m = /^Bearer\s+(\S+)\s*$/i.exec(request.headers.get("Authorization") ?? "");
  // Siempre se compara (aunque falte la cabecera) para no distinguir los casos por tiempo.
  const valido = await igualSeguro(m?.[1] ?? "", esperado);
  if (!m || !valido) {
    return error(401, "Token inválido o ausente (Authorization: Bearer <PUBLISH_TOKEN>)", undefined, {
      "WWW-Authenticate": 'Bearer realm="nina-alerta"',
    });
  }

  let bytes: Uint8Array;
  try {
    bytes = await leerCuerpo(request, MAX_PUBLICAR_BYTES);
  } catch (e) {
    if (e instanceof CuerpoDemasiadoGrande) {
      return error(413, `El cuerpo debe pesar menos de ${MAX_PUBLICAR_BYTES} bytes (5 MB); ¿se corrió con --campos?`);
    }
    throw e;
  }
  let datos: unknown;
  try {
    datos = JSON.parse(decodificarUtf8(bytes));
  } catch {
    return error(400, "El cuerpo no es JSON UTF-8 válido");
  }
  const r = validarPublicacion(datos);
  if (!r.ok) return error(400, `Cuerpo inválido: ${r.error}`);

  const recibido = new Date(deps.ahora()).toISOString().replace(/\.\d{3}Z$/, "Z");
  const meta = await guardarPublicacion(env.FORECAST, r.valor, recibido);
  log("publicado", {
    generado: meta.generado,
    generado_utc: meta.generado_utc,
    bytes: bytes.byteLength,
    lugares: meta.lugares.length,
    boletines: meta.boletines_ids.length,
  });
  return json({ ok: true, generado: r.valor.generado });
}
