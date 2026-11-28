// Envío diario (cron 11:00 UTC = 06:00 en Perú): a cada suscriptor, el boletín de su lugar.
// - Solo si el pronóstico es fresco (generado_utc hace menos de 30 h).
// - Secuencial con una pausa corta entre mensajes (límites de Telegram); 429 → espera retry_after y reintenta una vez.
// - 403 (el usuario bloqueó el bot o lo sacaron del grupo) → se borra la suscripción. Otros errores se loguean.
// - Como mucho MAX_ENVIOS_POR_CORRIDA mensajes por corrida (plan gratis: 50 subrequests por invocación). El avance
//   del día queda en FORECAST `envio:<fecha UTC>`: otra corrida el mismo día sigue desde el cursor y una corrida
//   repetida (los cron son "al menos una vez") no reenvía lo ya enviado.
import {
  FRESCURA_MAX_H,
  MAX_ENVIOS_DEFECTO,
  MAX_ESPERA_429_S,
  MAX_REINTENTOS_POR_CORRIDA,
  PAUSA_ENTRE_MENSAJES_MS,
} from "./config.ts";
import { log, logError } from "./http.ts";
import {
  borrarSuscripcion,
  guardarProgreso,
  leerBoletines,
  leerMeta,
  leerProgreso,
  leerSuscripcion,
  listarSuscripciones,
  type Meta,
  type Progreso,
  type SuscripcionListada,
} from "./store.ts";
import { llamarTelegram, mensaje, type Fetch, type RespuestaTelegram } from "./telegram.ts";
import { PIE_DIARIO } from "./textos.ts";

export interface DepsCron {
  fetch: Fetch;
  dormir: (ms: number) => Promise<void>;
}

export interface Envio {
  chat_id: number;
  lugar: string;
  texto: string;
}

export interface Omitido {
  chat_id: number;
  lugar: string | null;
  motivo: string;
}

export type ResumenCron =
  | { estado: "sin_pronostico" | "sin_boletines" | "sin_token" }
  | { estado: "desactualizado"; edad_h: number | null }
  | { estado: "ya_enviado"; fecha: string }
  | ({ estado: "parcial" | "completo"; fecha: string } & Omit<Progreso, "cursor" | "completo" | "generado">);

/** Edad del pronóstico en horas (null si `generado_utc` no se puede leer). */
export function edadHoras(meta: Meta, ahoraMs: number): number | null {
  const t = Date.parse(meta.generado_utc);
  return Number.isFinite(t) ? (ahoraMs - t) / 3600_000 : null;
}

export function pronosticoFresco(meta: Meta, ahoraMs: number): boolean {
  const h = edadHoras(meta, ahoraMs);
  return h !== null && h < FRESCURA_MAX_H;
}

/** Qué texto recibe cada suscriptor; los que no tienen lugar o cuyo lugar no tiene boletín se omiten. */
export function seleccionarEnvios(subs: SuscripcionListada[], textos: Record<string, string>): { envios: Envio[]; omitidos: Omitido[] } {
  const envios: Envio[] = [];
  const omitidos: Omitido[] = [];
  for (const s of subs) {
    if (s.lugar === null) omitidos.push({ chat_id: s.chat_id, lugar: null, motivo: "sin_lugar" });
    else if (typeof textos[s.lugar] !== "string") omitidos.push({ chat_id: s.chat_id, lugar: s.lugar, motivo: "sin_boletin" });
    else envios.push({ chat_id: s.chat_id, lugar: s.lugar, texto: textos[s.lugar] + PIE_DIARIO });
  }
  return { envios, omitidos };
}

export function maxEnvios(valor: string | undefined): number {
  const n = Number(valor);
  return Number.isInteger(n) && n >= 1 ? Math.min(n, 1000) : MAX_ENVIOS_DEFECTO;
}

export async function enviarBoletinesDiarios(env: Env, deps: DepsCron, scheduledTime: number): Promise<ResumenCron> {
  const token = env.TELEGRAM_BOT_TOKEN;
  if (!token) {
    logError("cron_sin_token", new Error("falta el secreto TELEGRAM_BOT_TOKEN"));
    return { estado: "sin_token" };
  }
  const meta = await leerMeta(env.FORECAST);
  if (!meta) {
    log("cron_sin_pronostico");
    return { estado: "sin_pronostico" };
  }
  if (!pronosticoFresco(meta, scheduledTime)) {
    const edad = edadHoras(meta, scheduledTime);
    log("cron_pronostico_desactualizado", { generado_utc: meta.generado_utc, edad_h: edad });
    return { estado: "desactualizado", edad_h: edad };
  }
  const fecha = new Date(scheduledTime).toISOString().slice(0, 10);
  const previo = await leerProgreso(env.FORECAST, fecha);
  if (previo?.completo) {
    log("cron_ya_enviado", { fecha });
    return { estado: "ya_enviado", fecha };
  }
  const boletines = await leerBoletines(env.FORECAST);
  if (!boletines) {
    log("cron_sin_boletines");
    return { estado: "sin_boletines" };
  }

  const p: Progreso = previo ?? { generado: meta.generado, cursor: null, completo: false, enviados: 0, fallidos: 0, bajas: 0, omitidos: 0 };
  let presupuesto = maxEnvios(env.MAX_ENVIOS_POR_CORRIDA);
  let reintentos = MAX_REINTENTOS_POR_CORRIDA;
  let cursor = p.cursor;
  let primero = true;

  const enviar = async (e: Envio): Promise<RespuestaTelegram> => {
    let r = await llamarTelegram(deps.fetch, token, "sendMessage", mensaje(e.chat_id, e.texto));
    if (r.status === 429 && reintentos > 0) {
      reintentos -= 1;
      await deps.dormir(Math.min(r.retry_after ?? 1, MAX_ESPERA_429_S) * 1000);
      r = await llamarTelegram(deps.fetch, token, "sendMessage", mensaje(e.chat_id, e.texto));
    }
    return r;
  };

  do {
    const pagina = await listarSuscripciones(env.SUBS, cursor, presupuesto);
    // Suscripciones sin metadata (no debería pasar): se lee el valor.
    const subs = await Promise.all(
      pagina.items.map(async (s) => (s.lugar !== null ? s : { chat_id: s.chat_id, lugar: (await leerSuscripcion(env.SUBS, s.chat_id))?.lugar ?? null })),
    );
    const { envios, omitidos } = seleccionarEnvios(subs, boletines.textos);
    for (const o of omitidos) log("cron_omitido", { ...o });
    p.omitidos += omitidos.length;
    for (const e of envios) {
      if (!primero) await deps.dormir(PAUSA_ENTRE_MENSAJES_MS);
      primero = false;
      let r: RespuestaTelegram;
      try {
        r = await enviar(e);
      } catch (err) {
        p.fallidos += 1;
        logError("cron_envio_fallido", err, { chat_id: e.chat_id, lugar: e.lugar });
        continue;
      }
      if (r.ok) {
        p.enviados += 1;
      } else if (r.status === 403) {
        await borrarSuscripcion(env.SUBS, e.chat_id);
        p.bajas += 1;
        log("cron_baja_por_bloqueo", { chat_id: e.chat_id, descripcion: r.description });
      } else {
        p.fallidos += 1;
        logError("cron_envio_fallido", new Error(r.description ?? `HTTP ${r.status}`), { chat_id: e.chat_id, lugar: e.lugar, status: r.status });
      }
    }
    presupuesto -= pagina.items.length;
    cursor = pagina.cursor;
  } while (cursor !== null && presupuesto > 0);

  p.cursor = cursor;
  p.completo = cursor === null;
  await guardarProgreso(env.FORECAST, fecha, p);
  const resumen: ResumenCron = {
    estado: p.completo ? "completo" : "parcial",
    fecha,
    enviados: p.enviados,
    fallidos: p.fallidos,
    bajas: p.bajas,
    omitidos: p.omitidos,
  };
  log("cron_resumen", { ...resumen, generado_utc: meta.generado_utc, pendientes: !p.completo });
  return resumen;
}
