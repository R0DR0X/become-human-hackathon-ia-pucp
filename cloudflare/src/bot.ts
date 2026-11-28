// Bot de Telegram por webhook: POST /telegram/webhook (cabecera X-Telegram-Bot-Api-Secret-Token).
// `interpretar` (pura) convierte una actualización en una acción; `ejecutar` la lleva a cabo con KV y la Bot API.
import { FRESCURA_MAX_H, ID_AUTORIDADES, ID_LUGAR_RE, MAX_WEBHOOK_BYTES } from "./config.ts";
import { CuerpoDemasiadoGrande, decodificarUtf8, error, igualSeguro, json, leerCuerpo, logError, metodoNoPermitido } from "./http.ts";
import {
  borrarSuscripcion,
  guardarSuscripcion,
  leerBoletines,
  leerMeta,
  leerSuscripcion,
  nombreDe,
  type Meta,
} from "./store.ts";
import { llamarTelegram, mensaje, PREFIJO_CALLBACK, tecladoLugares, type Fetch, type RespuestaTelegram } from "./telegram.ts";
import * as T from "./textos.ts";

export interface DepsBot {
  fetch: Fetch;
  ahora: () => number;
}

export type Accion =
  | { tipo: "start"; chat_id: number; lugar: string | null }
  | { tipo: "hoy" | "lugar" | "autoridad" | "baja" | "ayuda" | "desconocido"; chat_id: number }
  | { tipo: "elegir"; chat_id: number; lugar: string; callback_id: string }
  | { tipo: "ignorar" };

interface Chat {
  id?: unknown;
  type?: unknown;
}

const COMANDOS: Record<string, Accion["tipo"]> = {
  start: "start",
  hoy: "hoy",
  lugar: "lugar",
  autoridad: "autoridad",
  autoridades: "autoridad",
  baja: "baja",
  stop: "baja",
  ayuda: "ayuda",
  help: "ayuda",
};

function idChat(chat: Chat | undefined): number | null {
  const id = chat?.id;
  return typeof id === "number" && Number.isSafeInteger(id) ? id : null;
}

/** Actualización de Telegram → acción. Solo mensajes de texto y botones del teclado; el resto se ignora. */
export function interpretar(update: unknown): Accion {
  if (typeof update !== "object" || update === null) return { tipo: "ignorar" };
  const u = update as {
    message?: { chat?: Chat; text?: unknown };
    callback_query?: { id?: unknown; data?: unknown; message?: { chat?: Chat } };
  };

  const cb = u.callback_query;
  if (cb) {
    const chatId = idChat(cb.message?.chat);
    if (chatId === null || typeof cb.id !== "string" || typeof cb.data !== "string") return { tipo: "ignorar" };
    if (!cb.data.startsWith(PREFIJO_CALLBACK)) return { tipo: "ignorar" };
    return { tipo: "elegir", chat_id: chatId, lugar: cb.data.slice(PREFIJO_CALLBACK.length), callback_id: cb.id };
  }

  const msg = u.message;
  const chatId = idChat(msg?.chat);
  if (!msg || chatId === null) return { tipo: "ignorar" };
  const privado = msg.chat?.type === "private";
  const texto = typeof msg.text === "string" ? msg.text.trim() : "";
  // "/cmd", "/cmd@NombreDelBot" y "/cmd argumento" (deep link: "/start huaraz").
  const m = /^\/([A-Za-z_]+)(?:@[A-Za-z0-9_]+)?(?:\s+(\S+))?/.exec(texto);
  if (!m) return privado ? { tipo: "desconocido", chat_id: chatId } : { tipo: "ignorar" };
  const tipo = COMANDOS[(m[1] ?? "").toLowerCase()];
  if (!tipo) return privado ? { tipo: "desconocido", chat_id: chatId } : { tipo: "ignorar" };
  if (tipo === "start") return { tipo: "start", chat_id: chatId, lugar: m[2] ? m[2].toLowerCase() : null };
  if (tipo === "elegir" || tipo === "ignorar") return { tipo: "ignorar" };
  return { tipo, chat_id: chatId };
}

/** POST /telegram/webhook: verifica el secreto, responde 200 al toque y procesa en ctx.waitUntil. */
export async function manejarWebhook(request: Request, env: Env, ctx: ExecutionContext, deps: DepsBot): Promise<Response> {
  if (request.method !== "POST") return metodoNoPermitido("POST");
  const secreto = env.TELEGRAM_WEBHOOK_SECRET;
  if (!secreto) return error(503, "El Worker no tiene configurado el secreto TELEGRAM_WEBHOOK_SECRET");
  const dado = request.headers.get("X-Telegram-Bot-Api-Secret-Token");
  const valido = await igualSeguro(dado ?? "", secreto);
  if (dado === null || !valido) return error(401, "Token secreto del webhook inválido o ausente");

  let update: unknown;
  try {
    update = JSON.parse(decodificarUtf8(await leerCuerpo(request, MAX_WEBHOOK_BYTES)));
  } catch (e) {
    if (e instanceof CuerpoDemasiadoGrande) return error(413, "Actualización demasiado grande");
    return error(400, "La actualización no es JSON válido");
  }
  const accion = interpretar(update);
  if (accion.tipo !== "ignorar") {
    ctx.waitUntil(
      ejecutar(accion, env, deps).catch((e: unknown) => logError("bot_error", e, { accion: accion.tipo })),
    );
  }
  return json({ ok: true });
}

function frescoMs(meta: Meta, ahora: number): boolean {
  const t = Date.parse(meta.generado_utc);
  return Number.isFinite(t) && ahora - t < FRESCURA_MAX_H * 3600_000;
}

export async function ejecutar(accion: Exclude<Accion, { tipo: "ignorar" }>, env: Env, deps: DepsBot): Promise<void> {
  const token = env.TELEGRAM_BOT_TOKEN;
  if (!token) throw new Error("falta el secreto TELEGRAM_BOT_TOKEN");
  const chat = accion.chat_id;
  const enviar = async (metodo: string, payload: Record<string, unknown>): Promise<RespuestaTelegram> => {
    const r = await llamarTelegram(deps.fetch, token, metodo, payload);
    if (!r.ok) logError("telegram_error", new Error(r.description ?? `HTTP ${r.status}`), { metodo, status: r.status, chat_id: chat });
    return r;
  };
  const decir = (texto: string, meta?: Meta | null): Promise<RespuestaTelegram> =>
    enviar("sendMessage", mensaje(chat, texto, meta ? tecladoLugares(meta) : undefined));
  const ahoraIso = (): string => new Date(deps.ahora()).toISOString();

  /** Texto del boletín de `id`, con aviso si el pronóstico ya no está fresco; null si no hay. */
  const boletinDe = async (id: string, meta: Meta): Promise<string | null> => {
    const b = await leerBoletines(env.FORECAST);
    const texto = b?.textos[id];
    if (!texto) return null;
    return frescoMs(meta, deps.ahora()) ? texto : T.avisoDesactualizado(meta.emitido_local) + texto;
  };

  /** Suscribe el chat a `id` (lugar o "autoridades"), confirma y manda el boletín de hoy. */
  const suscribir = async (id: string, meta: Meta): Promise<boolean> => {
    const nombre = ID_LUGAR_RE.test(id) ? nombreDe(meta, id) : null;
    if (!nombre) return false;
    await guardarSuscripcion(env.SUBS, chat, id, ahoraIso());
    await decir(T.suscrito(nombre));
    const texto = await boletinDe(id, meta);
    await decir(texto ?? T.sinBoletinLugar(nombre));
    return true;
  };

  switch (accion.tipo) {
    case "start": {
      const meta = await leerMeta(env.FORECAST);
      if (!meta) {
        await decir(T.SIN_PRONOSTICO);
        return;
      }
      if (accion.lugar !== null) {
        if (await suscribir(accion.lugar, meta)) return;
        await decir(T.lugarDesconocido(accion.lugar), meta);
        return;
      }
      await decir(T.BIENVENIDA, meta);
      return;
    }
    case "elegir": {
      const meta = await leerMeta(env.FORECAST);
      const nombre = meta && ID_LUGAR_RE.test(accion.lugar) ? nombreDe(meta, accion.lugar) : null;
      await enviar("answerCallbackQuery", {
        callback_query_id: accion.callback_id,
        text: nombre ? `Listo: ${nombre}` : "Ese lugar ya no está disponible",
      });
      if (!meta) {
        await decir(T.SIN_PRONOSTICO);
        return;
      }
      if (!(await suscribir(accion.lugar, meta))) await decir(T.lugarDesconocido(accion.lugar), meta);
      return;
    }
    case "hoy": {
      const [meta, sub] = await Promise.all([leerMeta(env.FORECAST), leerSuscripcion(env.SUBS, chat)]);
      if (!meta) {
        await decir(T.SIN_PRONOSTICO);
        return;
      }
      if (!sub) {
        await decir(T.SIN_SUSCRIPCION, meta);
        return;
      }
      const texto = await boletinDe(sub.lugar, meta);
      await decir(texto ?? T.sinBoletinLugar(nombreDe(meta, sub.lugar) ?? sub.lugar));
      return;
    }
    case "lugar": {
      const [meta, sub] = await Promise.all([leerMeta(env.FORECAST), leerSuscripcion(env.SUBS, chat)]);
      if (!meta) {
        await decir(T.SIN_PRONOSTICO);
        return;
      }
      const actual = sub ? nombreDe(meta, sub.lugar) : null;
      await decir(actual ? T.lugarActual(actual) : T.ELIGE_LUGAR, meta);
      return;
    }
    case "autoridad": {
      const meta = await leerMeta(env.FORECAST);
      const texto = meta ? await boletinDe(ID_AUTORIDADES, meta) : null;
      await decir(texto ?? T.SIN_BOLETIN_AUTORIDADES);
      return;
    }
    case "baja": {
      const habia = await borrarSuscripcion(env.SUBS, chat);
      await decir(habia ? T.BAJA_OK : T.BAJA_SIN_SUSCRIPCION);
      return;
    }
    case "ayuda":
      await decir(T.AYUDA);
      return;
    case "desconocido":
      await decir(T.NO_ENTENDI);
      return;
  }
}
