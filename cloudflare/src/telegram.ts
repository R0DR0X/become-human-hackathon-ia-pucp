// Cliente mínimo de la Bot API de Telegram (solo fetch). El token va en la URL: nunca se loguea la URL.
import { ID_AUTORIDADES, NOMBRE_AUTORIDADES, TELEGRAM_MAX_CHARS } from "./config.ts";
import type { Meta } from "./store.ts";

export type Fetch = (input: string, init?: RequestInit) => Promise<Response>;

export interface RespuestaTelegram {
  ok: boolean;
  status: number;
  description?: string;
  retry_after?: number;
}

export interface BotonInline {
  text: string;
  callback_data: string;
}

export interface TecladoInline {
  inline_keyboard: BotonInline[][];
}

export async function llamarTelegram(
  fetchImpl: Fetch,
  token: string,
  metodo: string,
  payload: Record<string, unknown>,
): Promise<RespuestaTelegram> {
  const r = await fetchImpl(`https://api.telegram.org/bot${token}/${metodo}`, {
    method: "POST",
    headers: { "Content-Type": "application/json; charset=utf-8" },
    body: JSON.stringify(payload),
  });
  let cuerpo: { ok?: boolean; description?: string; parameters?: { retry_after?: number } } = {};
  try {
    cuerpo = await r.json();
  } catch {
    // Respuesta sin JSON (p. ej. un 502 de un proxy): queda solo el estado.
  }
  const out: RespuestaTelegram = { ok: r.ok && cuerpo.ok !== false, status: r.status };
  if (typeof cuerpo.description === "string") out.description = cuerpo.description.slice(0, 300);
  if (typeof cuerpo.parameters?.retry_after === "number") out.retry_after = cuerpo.parameters.retry_after;
  return out;
}

/** Recorta a `max` caracteres (UTF-16, más estricto que el conteo de Telegram), avisando del corte. */
export function recortar(texto: string, max: number = TELEGRAM_MAX_CHARS): string {
  if (texto.length <= max) return texto;
  const aviso = "\n… (mensaje recortado; el boletín completo está en la web)";
  let corte = max - aviso.length;
  // No partir un par sustituto (emoji, etc.).
  const c = texto.charCodeAt(corte - 1);
  if (c >= 0xd800 && c <= 0xdbff) corte -= 1;
  return texto.slice(0, corte) + aviso;
}

/** Payload de sendMessage en texto plano (sin parse_mode) y sin vista previa de enlaces. */
export function mensaje(chatId: number, texto: string, teclado?: TecladoInline): Record<string, unknown> {
  const p: Record<string, unknown> = {
    chat_id: chatId,
    text: recortar(texto),
    link_preview_options: { is_disabled: true },
  };
  if (teclado) p["reply_markup"] = teclado;
  return p;
}

export const PREFIJO_CALLBACK = "lugar:";

/** Teclado con los lugares de la última publicación, de a dos por fila, más el boletín de autoridades. */
export function tecladoLugares(meta: Meta): TecladoInline {
  const botones: BotonInline[] = meta.lugares.map((l) => ({ text: l.nombre, callback_data: `${PREFIJO_CALLBACK}${l.id}` }));
  const filas: BotonInline[][] = [];
  for (let i = 0; i < botones.length; i += 2) filas.push(botones.slice(i, i + 2));
  if (meta.boletines_ids.includes(ID_AUTORIDADES)) {
    filas.push([{ text: NOMBRE_AUTORIDADES, callback_data: `${PREFIJO_CALLBACK}${ID_AUTORIDADES}` }]);
  }
  return { inline_keyboard: filas };
}
