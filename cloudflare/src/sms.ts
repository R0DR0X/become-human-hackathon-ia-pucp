// SMS: número peruano, texto apto para GSM-7 y el proveedor de envío, elegido por los secretos que existan
// (en este orden de prioridad):
// 1. Twilio (sin celular propio; la prueba gratuita envía a números verificados): TWILIO_ACCOUNT_SID,
//    TWILIO_AUTH_TOKEN y TWILIO_FROM (número) o TWILIO_MESSAGING_SERVICE_SID.
//    POST https://api.twilio.com/2010-04-01/Accounts/{SID}/Messages.json, form-urlencoded To/From|MessagingServiceSid/Body,
//    HTTP Basic SID:token.
// 2. SMSGate / SMS Gateway for Android (código abierto, nube gratuita; un celular Android con SIM hace de pasarela):
//    SMSGATE_USER, SMSGATE_PASSWORD y opcional SMSGATE_URL (por defecto https://api.sms-gate.app/3rdparty/v1).
//    POST {base}/messages, HTTP Basic usuario:clave, JSON {textMessage: {text}, phoneNumbers: [...]}
//    (verificado en https://docs.sms-gate.app/features/sending-messages/; el campo `message` está obsoleto).
// 3. textbee (https://textbee.dev, app Android + SIM, API alojada) si existe TEXTBEE_API_KEY:
//    POST https://api.textbee.dev/api/v1/gateway/send-sms, cabecera x-api-key, cuerpo {recipients, message[, deviceId]}.
// 4. simulado si no hay secretos: guarda cada envío en SUBS `smslog:<hora>:<teléfono>` (7 días) y lo loguea, para que
//    la demo funcione de punta a punta sin gastar SMS.
import { SMSGATE_URL_DEFECTO, SMSLOG_PREFIJO, SMS_MAX_CHARS, TEXTBEE_URL, TWILIO_URL } from "./config.ts";
import { log } from "./http.ts";

export type Fetch = (input: string, init?: RequestInit) => Promise<Response>;

export interface ResultadoEnvio {
  ok: boolean;
  status: number;
  detalle?: string;
}

export interface EnviadorSms {
  nombre: "twilio" | "smsgate" | "textbee" | "simulado";
  enviar(telefono: string, texto: string): Promise<ResultadoEnvio>;
}

/** Secretos opcionales (no están en `secrets.required`: sin ellos se usa el simulador). */
export type EnvSms = Env & {
  TWILIO_ACCOUNT_SID?: string;
  TWILIO_AUTH_TOKEN?: string;
  TWILIO_FROM?: string;
  TWILIO_MESSAGING_SERVICE_SID?: string;
  SMSGATE_USER?: string;
  SMSGATE_PASSWORD?: string;
  SMSGATE_URL?: string;
  TEXTBEE_API_KEY?: string;
  TEXTBEE_DEVICE_ID?: string;
};

/**
 * Celular peruano → "+519XXXXXXXX", o null. Acepta espacios, guiones, puntos, paréntesis y los prefijos
 * +51, 0051 o 51 delante de los 9 dígitos que empiezan con 9.
 */
export function normalizarTelefono(entrada: unknown): string | null {
  if (typeof entrada !== "string" || entrada.length > 30) return null;
  let s = entrada.replace(/[\s\-.()]/g, "");
  if (s.startsWith("+")) s = s.slice(1);
  else if (s.startsWith("00")) s = s.slice(2);
  if (s.length === 11 && s.startsWith("51")) s = s.slice(2);
  return /^9\d{8}$/.test(s) ? `+51${s}` : null;
}

/** "+51987654321" → "+51 9** *** 321" (para logs y respuestas: no se muestra el número completo). */
export function enmascarar(telefono: string): string {
  return `${telefono.slice(0, 3)} ${telefono.slice(3, 4)}** *** ${telefono.slice(-3)}`;
}

/**
 * Texto apto para GSM-7 (160 caracteres por SMS, 153 por segmento al concatenar): sin tildes (á→a; la ñ y la é sí
 * están en GSM-7 pero se pasan a n/e para no arriesgar), sin símbolos fuera del alfabeto básico, cortado a
 * `max` caracteres.
 */
export function textoSms(texto: string, max = SMS_MAX_CHARS): string {
  const plano = texto
    .normalize("NFD")
    .replace(/[̀-ͯ]/g, "")
    .replace(/[°º]/g, "")
    .replace(/[«»“”]/g, '"')
    .replace(/[‘’]/g, "'")
    .replace(/[–—]/g, "-")
    .replace(/·/g, "-")
    .replace(/[^\x20-\x7e\n]/g, "")
    .replace(/[ \t]+/g, " ")
    .trim();
  return plano.length <= max ? plano : plano.slice(0, max - 3).trimEnd() + "...";
}

/** Respuesta HTTP → resultado; en error guarda hasta 200 caracteres del cuerpo para el log. */
async function resultado(r: Response): Promise<ResultadoEnvio> {
  if (r.ok) return { ok: true, status: r.status };
  const detalle = (await r.text().catch(() => "")).slice(0, 200);
  return { ok: false, status: r.status, detalle };
}

const basica = (usuario: string, clave: string) => `Basic ${btoa(`${usuario}:${clave}`)}`;

function enviadorTwilio(sid: string, token: string, remitente: { From: string } | { MessagingServiceSid: string }, fetchImpl: Fetch): EnviadorSms {
  const url = TWILIO_URL.replace("{SID}", encodeURIComponent(sid));
  return {
    nombre: "twilio",
    async enviar(telefono, texto) {
      const cuerpo = new URLSearchParams({ To: telefono, ...remitente, Body: texto });
      return resultado(
        await fetchImpl(url, {
          method: "POST",
          headers: { Authorization: basica(sid, token), "Content-Type": "application/x-www-form-urlencoded" },
          body: cuerpo.toString(),
        }),
      );
    },
  };
}

function enviadorSmsGate(usuario: string, clave: string, base: string, fetchImpl: Fetch): EnviadorSms {
  const url = `${base.replace(/\/+$/, "")}/messages`;
  return {
    nombre: "smsgate",
    async enviar(telefono, texto) {
      return resultado(
        await fetchImpl(url, {
          method: "POST",
          headers: { Authorization: basica(usuario, clave), "Content-Type": "application/json" },
          body: JSON.stringify({ textMessage: { text: texto }, phoneNumbers: [telefono] }),
        }),
      );
    },
  };
}

function enviadorTextbee(clave: string, dispositivo: string | undefined, fetchImpl: Fetch): EnviadorSms {
  return {
    nombre: "textbee",
    async enviar(telefono, texto) {
      return resultado(
        await fetchImpl(TEXTBEE_URL, {
          method: "POST",
          headers: { "x-api-key": clave, "Content-Type": "application/json" },
          body: JSON.stringify({ recipients: [telefono], message: texto, ...(dispositivo ? { deviceId: dispositivo } : {}) }),
        }),
      );
    },
  };
}

function enviadorSimulado(env: EnvSms, ahora: () => number): EnviadorSms {
  return {
    nombre: "simulado",
    async enviar(telefono, texto) {
      const hora = new Date(ahora()).toISOString();
      await env.SUBS.put(`${SMSLOG_PREFIJO}${hora}:${telefono}`, JSON.stringify({ telefono, texto, hora }), {
        expirationTtl: 7 * 24 * 3600,
      });
      log("sms_simulado", { telefono: enmascarar(telefono), caracteres: texto.length });
      return { ok: true, status: 200 };
    },
  };
}

/** Elige el proveedor por los secretos presentes: Twilio > SMSGate > textbee > simulado (ver el encabezado). */
export function crearEnviador(env: EnvSms, fetchImpl: Fetch, ahora: () => number): EnviadorSms {
  const { TWILIO_ACCOUNT_SID: sid, TWILIO_AUTH_TOKEN: token, TWILIO_FROM: desde, TWILIO_MESSAGING_SERVICE_SID: servicio } = env;
  if (sid && token && (desde || servicio)) {
    return enviadorTwilio(sid, token, servicio ? { MessagingServiceSid: servicio } : { From: desde as string }, fetchImpl);
  }
  if (env.SMSGATE_USER && env.SMSGATE_PASSWORD) {
    return enviadorSmsGate(env.SMSGATE_USER, env.SMSGATE_PASSWORD, env.SMSGATE_URL || SMSGATE_URL_DEFECTO, fetchImpl);
  }
  if (env.TEXTBEE_API_KEY) return enviadorTextbee(env.TEXTBEE_API_KEY, env.TEXTBEE_DEVICE_ID, fetchImpl);
  return enviadorSimulado(env, ahora);
}
