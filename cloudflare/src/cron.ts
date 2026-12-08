// Envío diario (cron 11:00 UTC = 06:00 en Perú): a cada suscriptor de SMS, el aviso de su lugar o de su celda de
// 3 km, solo si en las próximas 24 h hay al menos un peligro moderado (nivel 1). Sin peligro no se envía nada.
// - Solo si el pronóstico es fresco (generado_utc hace menos de 30 h).
// - Proveedor: Twilio, SMSGate o textbee según los secretos presentes; si no, el simulador (SUBS `smslog:*`). Ver sms.ts.
// - Como mucho MAX_ENVIOS_POR_CORRIDA suscriptores por corrida (plan gratis: 50 subrequests por invocación). El
//   avance del día queda en FORECAST `envio:<fecha UTC>`: otra corrida el mismo día sigue desde el cursor y una
//   corrida repetida (los cron son "al menos una vez") no reenvía lo ya enviado.
import { decodificarGrillas, mensajeDelDia, type Pronostico } from "./alertas.ts";
import { FRESCURA_MAX_H, MAX_ENVIOS_DEFECTO, type Peligro } from "./config.ts";
import { log, logError } from "./http.ts";
import { crearEnviador, enmascarar, type EnvSms, type Fetch } from "./sms.ts";
import {
  guardarProgreso,
  leerMeta,
  leerProgreso,
  leerPronostico,
  leerSuscripcionSms,
  listarSuscripcionesSms,
  type Meta,
  type Progreso,
} from "./store.ts";
import { urlBaja } from "./suscripcion.ts";

export interface DepsCron {
  fetch: Fetch;
  ahora: () => number;
  dormir: (ms: number) => Promise<void>;
}

export type ResumenCron =
  | { estado: "sin_pronostico" }
  | { estado: "desactualizado"; edad_h: number | null }
  | { estado: "ya_enviado"; fecha: string }
  | ({ estado: "parcial" | "completo"; fecha: string; proveedor: string } & Omit<Progreso, "cursor" | "completo" | "generado">);

/** Edad del pronóstico en horas (null si `generado_utc` no se puede leer). */
export function edadHoras(meta: Pick<Meta, "generado_utc">, ahoraMs: number): number | null {
  const t = Date.parse(meta.generado_utc);
  return Number.isFinite(t) ? (ahoraMs - t) / 3600_000 : null;
}

export function pronosticoFresco(meta: Pick<Meta, "generado_utc">, ahoraMs: number): boolean {
  const h = edadHoras(meta, ahoraMs);
  return h !== null && h < FRESCURA_MAX_H;
}

export function maxEnvios(valor: string | undefined): number {
  const n = Number(valor);
  return Number.isInteger(n) && n >= 1 ? Math.min(n, 1000) : MAX_ENVIOS_DEFECTO;
}

export async function enviarBoletinesDiarios(env: EnvSms, deps: DepsCron, scheduledTime: number): Promise<ResumenCron> {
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
  const p: Pronostico | null = await leerPronostico(env.FORECAST);
  if (!p) {
    log("cron_sin_pronostico");
    return { estado: "sin_pronostico" };
  }

  const prog: Progreso = previo ?? { generado: meta.generado, cursor: null, completo: false, enviados: 0, fallidos: 0, omitidos: 0 };
  const enviador = crearEnviador(env, deps.fetch, deps.ahora);
  const baja = urlBaja(env);
  let grillas: Partial<Record<Peligro, Uint8Array>> | null = null;
  let presupuesto = maxEnvios(env.MAX_ENVIOS_POR_CORRIDA);
  let cursor = prog.cursor;

  do {
    const pagina = await listarSuscripcionesSms(env.SUBS, cursor, presupuesto);
    for (const s of pagina.items) {
      // Suscripciones sin metadata (no debería pasar): se lee el valor.
      const objetivo = s.objetivo ?? (await leerSuscripcionSms(env.SUBS, s.telefono))?.objetivo ?? null;
      if (!objetivo) {
        prog.omitidos += 1;
        continue;
      }
      if (objetivo.tipo === "celda" && grillas === null) grillas = await decodificarGrillas(p);
      const m = mensajeDelDia(p, objetivo, grillas ?? {}, scheduledTime, baja);
      if (m.texto === null) {
        prog.omitidos += 1;
        continue;
      }
      try {
        const r = await enviador.enviar(s.telefono, m.texto);
        if (r.ok) prog.enviados += 1;
        else {
          prog.fallidos += 1;
          logError("cron_envio_fallido", new Error(r.detalle || `HTTP ${r.status}`), { telefono: enmascarar(s.telefono), status: r.status });
        }
      } catch (err) {
        prog.fallidos += 1;
        logError("cron_envio_fallido", err, { telefono: enmascarar(s.telefono) });
      }
    }
    presupuesto -= pagina.items.length;
    cursor = pagina.cursor;
  } while (cursor !== null && presupuesto > 0);

  prog.cursor = cursor;
  prog.completo = cursor === null;
  await guardarProgreso(env.FORECAST, fecha, prog);
  const resumen: ResumenCron = {
    estado: prog.completo ? "completo" : "parcial",
    fecha,
    proveedor: enviador.nombre,
    enviados: prog.enviados,
    fallidos: prog.fallidos,
    omitidos: prog.omitidos,
  };
  log("cron_resumen", { ...resumen, generado_utc: meta.generado_utc, pendientes: !prog.completo });
  return resumen;
}
