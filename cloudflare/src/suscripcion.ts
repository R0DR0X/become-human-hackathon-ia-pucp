// POST /api/suscribir y POST /api/baja: avisos por SMS (ver README.md, "Avisos por SMS").
import { celdaMasCercana, lugarMasCercano, mensajeBienvenida, type Objetivo } from "./alertas.ts";
import {
  LIMITE_POR_IP_H,
  LIMITE_POR_TELEFONO_H,
  LIMITE_PREFIJO,
  MAX_SUSCRIBIR_BYTES,
  URL_PUBLICA_DEFECTO,
} from "./config.ts";
import { CuerpoDemasiadoGrande, decodificarUtf8, error, json, leerCuerpo, log, logError } from "./http.ts";
import { crearEnviador, enmascarar, normalizarTelefono, type EnvSms, type Fetch } from "./sms.ts";
import { borrarSuscripcionSms, guardarSuscripcionSms, leerPronostico } from "./store.ts";

export interface DepsSuscripcion {
  fetch: Fetch;
  ahora: () => number;
}

/** Lo que acepta quien marca la casilla en la web; se guarda con la fecha. */
export const TEXTO_CONSENTIMIENTO =
  "Acepto recibir avisos de Nina Alerta por SMS en este número (como máximo uno al día). Puedo darme de baja cuando quiera.";

/** URL de baja para el SMS, sin "https://" (ahorra caracteres). */
export function urlBaja(env: Env): string {
  const base = (env as Env & { URL_PUBLICA?: string }).URL_PUBLICA || URL_PUBLICA_DEFECTO;
  return `${base.replace(/^https?:\/\//, "").replace(/\/+$/, "")}/baja`;
}

/** Cuenta un pedido en la ventana de la hora actual; true si ya se pasó del límite (no cuenta el pedido). */
async function excedido(kv: KVNamespace, clave: string, max: number, ahoraMs: number): Promise<boolean> {
  const k = `${LIMITE_PREFIJO}${clave}:${Math.floor(ahoraMs / 3600_000)}`;
  const n = Number(await kv.get(k)) || 0;
  if (n >= max) return true;
  await kv.put(k, String(n + 1), { expirationTtl: 3700 });
  return false;
}

async function leerJson(request: Request): Promise<Record<string, unknown> | Response> {
  let texto: string;
  try {
    texto = decodificarUtf8(await leerCuerpo(request, MAX_SUSCRIBIR_BYTES));
  } catch (e) {
    if (e instanceof CuerpoDemasiadoGrande) return error(413, "Cuerpo demasiado grande");
    return error(400, "El cuerpo no es UTF-8 válido");
  }
  try {
    const d: unknown = JSON.parse(texto);
    if (typeof d === "object" && d !== null && !Array.isArray(d)) return d as Record<string, unknown>;
  } catch {
    /* abajo */
  }
  return error(400, "El cuerpo debe ser un objeto JSON");
}

const LIMITE_MSG = "Demasiados intentos; prueba de nuevo en una hora.";

function ip(request: Request): string {
  return request.headers.get("CF-Connecting-IP") ?? "desconocida";
}

const redondear = (x: number): number => Math.round(x * 1000) / 1000;

export async function suscribir(request: Request, env: EnvSms, deps: DepsSuscripcion): Promise<Response> {
  const ahoraMs = deps.ahora();
  const d = await leerJson(request);
  if (d instanceof Response) return d;
  if (await excedido(env.SUBS, `ip:${ip(request)}`, LIMITE_POR_IP_H, ahoraMs)) return error(429, LIMITE_MSG);
  if (d["consentimiento"] !== true) {
    return error(400, "Para suscribirte tienes que aceptar recibir los avisos por SMS (consentimiento: true).");
  }
  const telefono = normalizarTelefono(d["telefono"]);
  if (!telefono) return error(400, "Escribe un celular de Perú de 9 dígitos que empiece con 9 (por ejemplo 987 654 321).");
  if (await excedido(env.SUBS, `tel:${telefono}`, LIMITE_POR_TELEFONO_H, ahoraMs)) return error(429, LIMITE_MSG);

  const p = await leerPronostico(env.FORECAST);
  if (!p) return error(503, "Todavía no hay un pronóstico publicado; intenta más tarde.");

  let objetivo: Objetivo;
  let nombre: string;
  let ubicacion: { lat: number; lon: number } | null = null;
  const lugarId = d["lugar"];
  const lat = d["lat"];
  const lon = d["lon"];
  if (typeof lugarId === "string" && lugarId !== "") {
    const l = p.lugares.find((x) => x.id === lugarId);
    if (!l) return error(400, `No conozco el lugar '${lugarId.slice(0, 40)}'`, { lugares: p.lugares.map((x) => x.id) });
    objetivo = { tipo: "lugar", id: l.id };
    nombre = l.nombre;
  } else if (typeof lat === "number" && typeof lon === "number") {
    const celda = celdaMasCercana(p.grilla, lat, lon);
    if (!celda) {
      return error(422, "Tu ubicación está fuera de la zona que cubre Nina Alerta (Callejón de Huaylas y Conchucos, Áncash).", {
        fuera_de_cobertura: true,
      });
    }
    const cerca = lugarMasCercano(p.lugares, lat, lon);
    objetivo = { tipo: "celda", ...celda, cerca: cerca?.nombre ?? "tu ubicación" };
    nombre = `tu zona (cerca de ${objetivo.cerca})`;
    ubicacion = { lat: redondear(lat), lon: redondear(lon) };
  } else {
    return error(400, "Indica un lugar (lugar) o tu ubicación (lat y lon).");
  }

  const ahora = new Date(ahoraMs).toISOString();
  await guardarSuscripcionSms(
    env.SUBS,
    { telefono, objetivo, nombre, ubicacion, consentimiento: { texto: TEXTO_CONSENTIMIENTO, fecha: ahora } },
    ahora,
  );
  const enviador = crearEnviador(env, deps.fetch, deps.ahora);
  let bienvenida = false;
  try {
    bienvenida = (await enviador.enviar(telefono, mensajeBienvenida(nombre, urlBaja(env)))).ok;
  } catch (e) {
    logError("sms_bienvenida_fallida", e, { telefono: enmascarar(telefono) });
  }
  log("suscripcion_sms", { telefono: enmascarar(telefono), objetivo: objetivo.tipo, proveedor: enviador.nombre });
  return json({ ok: true, telefono: enmascarar(telefono), nombre, proveedor: enviador.nombre, sms_bienvenida: bienvenida });
}

export async function darDeBaja(request: Request, env: EnvSms, deps: DepsSuscripcion): Promise<Response> {
  const d = await leerJson(request);
  if (d instanceof Response) return d;
  if (await excedido(env.SUBS, `ip:${ip(request)}`, LIMITE_POR_IP_H, deps.ahora())) return error(429, LIMITE_MSG);
  const telefono = normalizarTelefono(d["telefono"]);
  if (!telefono) return error(400, "Escribe el celular de Perú con el que te suscribiste (9 dígitos, empieza con 9).");
  const borrado = await borrarSuscripcionSms(env.SUBS, telefono);
  log("baja_sms", { telefono: enmascarar(telefono), borrado });
  // Misma respuesta exista o no la suscripción: no revela qué números están suscritos.
  return json({ ok: true });
}
