// Dobles de prueba: KV en memoria, fetch de Telegram falso, ExecutionContext y el cuerpo de publicación armado
// con las muestras reales de app/web/data (las mismas que publica app/engine/publicar.py).
import { readFileSync } from "node:fs";
import { crearWorker } from "../src/index.ts";

export const PRONOSTICO = JSON.parse(readFileSync(new URL("../../app/web/data/pronostico.json", import.meta.url), "utf8"));
export const BOLETINES = JSON.parse(readFileSync(new URL("../../app/web/data/boletines.json", import.meta.url), "utf8"));
export const GENERADO = "2026-11-28T23:15:04Z";
/** Reloj de los tests: la hora del envío del motor (pronóstico generado 19:09:42Z, 4 h antes). */
export const AHORA = Date.parse(GENERADO);

export const TOKEN_PUBLICAR = "token-publicar-de-prueba";
export const SECRETO_WEBHOOK = "secreto-webhook-de-prueba";
export const BASE = "https://nina-alerta.example.workers.dev";

export function cuerpoPublicacion(extra = {}) {
  return { pronostico: structuredClone(PRONOSTICO), boletines: structuredClone(BOLETINES), generado: GENERADO, ...extra };
}

/** KVNamespace en memoria con lo que usa el Worker: get (text/json/stream), put (metadata), delete, list. */
export class KVFalso {
  constructor() {
    this.datos = new Map();
    this.escrituras = 0;
    this.borrados = 0;
  }
  async get(clave, opciones) {
    const tipo = typeof opciones === "string" ? opciones : (opciones?.type ?? "text");
    const e = this.datos.get(clave);
    if (!e) return null;
    if (tipo === "json") return JSON.parse(e.valor);
    if (tipo === "stream") return new Blob([e.valor]).stream();
    return e.valor;
  }
  async put(clave, valor, opciones = {}) {
    if (typeof valor !== "string") throw new Error("el KV falso solo guarda texto");
    this.escrituras += 1;
    this.datos.set(clave, { valor, metadata: opciones.metadata ?? null, expirationTtl: opciones.expirationTtl });
  }
  async delete(clave) {
    this.borrados += 1;
    this.datos.delete(clave);
  }
  async list({ prefix = "", limit = 1000, cursor } = {}) {
    const claves = [...this.datos.keys()].filter((k) => k.startsWith(prefix)).sort();
    const desde = cursor ? Number(cursor) : 0;
    const pagina = claves.slice(desde, desde + limit);
    const fin = desde + pagina.length >= claves.length;
    return {
      keys: pagina.map((name) => ({ name, metadata: this.datos.get(name).metadata ?? undefined })),
      list_complete: fin,
      ...(fin ? {} : { cursor: String(desde + pagina.length) }),
    };
  }
  json(clave) {
    const e = this.datos.get(clave);
    return e ? JSON.parse(e.valor) : null;
  }
}

export function crearEnv(extra = {}) {
  return {
    SUBS: new KVFalso(),
    FORECAST: new KVFalso(),
    PUBLISH_TOKEN: TOKEN_PUBLICAR,
    TELEGRAM_BOT_TOKEN: "123456:token-bot-de-prueba",
    TELEGRAM_WEBHOOK_SECRET: SECRETO_WEBHOOK,
    MAX_ENVIOS_POR_CORRIDA: "40",
    ...extra,
  };
}

export function crearCtx() {
  return {
    promesas: [],
    waitUntil(p) {
      this.promesas.push(p);
    },
    passThroughOnException() {},
    async terminar() {
      await Promise.all(this.promesas);
    },
  };
}

/**
 * fetch falso de la Bot API: guarda cada llamada {metodo, payload, token} y responde con `responder(llamada, n)`,
 * que devuelve {status, body} (por defecto 200 {"ok": true}). Cualquier URL que no sea de Telegram falla el test.
 */
export function crearFetchTelegram(responder = () => ({ status: 200, body: { ok: true, result: {} } })) {
  const llamadas = [];
  const fetchFalso = async (url, init) => {
    const m = /^https:\/\/api\.telegram\.org\/bot([^/]+)\/(\w+)$/.exec(url);
    if (!m) throw new Error(`fetch inesperado a ${url}`);
    const llamada = { token: m[1], metodo: m[2], payload: JSON.parse(init.body) };
    llamadas.push(llamada);
    const r = responder(llamada, llamadas.length);
    return new Response(JSON.stringify(r.body), { status: r.status, headers: { "Content-Type": "application/json" } });
  };
  return { fetch: fetchFalso, llamadas };
}

/** Worker con reloj fijo, fetch falso y pausas registradas (sin esperar de verdad). */
export function crearPrueba({ env = crearEnv(), responder, ahora = AHORA } = {}) {
  const tg = crearFetchTelegram(responder);
  const pausas = [];
  const worker = crearWorker({ fetch: tg.fetch, ahora: () => ahora, dormir: async (ms) => void pausas.push(ms) });
  const pedir = async (ruta, init = {}) => {
    const ctx = crearCtx();
    const r = await worker.fetch(new Request(BASE + ruta, init), env, ctx);
    await ctx.terminar();
    return r;
  };
  return { worker, env, tg, pausas, pedir };
}

export function publicarInit(cuerpo, token = TOKEN_PUBLICAR, headers = {}) {
  const body = typeof cuerpo === "string" ? cuerpo : JSON.stringify(cuerpo);
  return {
    method: "POST",
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      ...(token === null ? {} : { Authorization: `Bearer ${token}` }),
      ...headers,
    },
    body,
  };
}

export async function publicarMuestra(prueba) {
  const r = await prueba.pedir("/api/publicar", publicarInit(cuerpoPublicacion()));
  if (r.status !== 200) throw new Error(`publicar falló: ${r.status} ${await r.text()}`);
}

let siguienteUpdate = 1;
export function mensajeTexto(texto, chatId = 42, tipo = "private") {
  return { update_id: siguienteUpdate++, message: { message_id: 1, date: 0, chat: { id: chatId, type: tipo }, text: texto } };
}

export function botonPulsado(data, chatId = 42) {
  return {
    update_id: siguienteUpdate++,
    callback_query: { id: `cb${siguienteUpdate}`, data, from: { id: chatId }, message: { message_id: 7, chat: { id: chatId, type: "private" } } },
  };
}

export function webhookInit(update, secreto = SECRETO_WEBHOOK) {
  return {
    method: "POST",
    headers: { "Content-Type": "application/json", ...(secreto === null ? {} : { "X-Telegram-Bot-Api-Secret-Token": secreto }) },
    body: JSON.stringify(update),
  };
}
