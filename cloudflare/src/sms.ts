// SMS: número peruano, texto apto para GSM-7 y el proveedor de envío.
// - textbee (https://textbee.dev, app Android + SIM, API alojada) si existe el secreto TEXTBEE_API_KEY:
//   POST https://api.textbee.dev/api/v1/gateway/send-sms, cabecera x-api-key, cuerpo {recipients, message[, deviceId]}.
// - simulado si no hay secreto: guarda cada envío en SUBS `smslog:<hora>:<teléfono>` (7 días) y lo loguea, para que
//   la demo funcione de punta a punta sin gastar SMS.
import { SMSLOG_PREFIJO, SMS_MAX_CHARS, TEXTBEE_URL } from "./config.ts";
import { log } from "./http.ts";

export type Fetch = (input: string, init?: RequestInit) => Promise<Response>;

export interface ResultadoEnvio {
  ok: boolean;
  status: number;
  detalle?: string;
}

export interface EnviadorSms {
  nombre: "textbee" | "simulado";
  enviar(telefono: string, texto: string): Promise<ResultadoEnvio>;
}

/** Secretos opcionales (no están en `secrets.required`: sin ellos se usa el simulador). */
export type EnvSms = Env & { TEXTBEE_API_KEY?: string; TEXTBEE_DEVICE_ID?: string };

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

export function crearEnviador(env: EnvSms, fetchImpl: Fetch, ahora: () => number): EnviadorSms {
  const clave = env.TEXTBEE_API_KEY;
  if (clave) {
    const dispositivo = env.TEXTBEE_DEVICE_ID;
    return {
      nombre: "textbee",
      async enviar(telefono, texto) {
        const r = await fetchImpl(TEXTBEE_URL, {
          method: "POST",
          headers: { "x-api-key": clave, "Content-Type": "application/json" },
          body: JSON.stringify({ recipients: [telefono], message: texto, ...(dispositivo ? { deviceId: dispositivo } : {}) }),
        });
        if (r.ok) return { ok: true, status: r.status };
        const detalle = (await r.text().catch(() => "")).slice(0, 200);
        return { ok: false, status: r.status, detalle };
      },
    };
  }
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
