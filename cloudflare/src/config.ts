// Constantes del Worker. Los límites salen del contrato de T35 (odd/tasks/model-iteration.md) y de app/engine.

/** Cuerpo de POST /api/publicar: se acepta si pesa menos de 5 MB (sin `--campos` pesa ~100 KB). */
export const MAX_PUBLICAR_BYTES = 5_000_000;
/** El cron solo envía si el pronóstico tiene menos de estas horas. */
export const FRESCURA_MAX_H = 30;
/** Mensajes por corrida del cron si la variable MAX_ENVIOS_POR_CORRIDA falta o no es válida. */
export const MAX_ENVIOS_DEFECTO = 40;

/** Ids de lugar del motor (app/engine/places.py): minúsculas, dígitos y guion bajo. */
export const ID_LUGAR_RE = /^[a-z0-9_]{1,40}$/;

/** Claves en el KV FORECAST. */
export const KV_PRONOSTICO = "pronostico";
export const KV_BOLETINES = "boletines";
export const KV_META = "meta";
export const KV_ENVIO_PREFIJO = "envio:";

export const CACHE_LECTURA = "public, max-age=300";
export const CACHE_NINGUNO = "no-store";

// ---------------------------------------------------------------- SMS
/** textbee (https://github.com/textbee/textbee): envío por la API alojada, con el celular Android como pasarela. */
export const TEXTBEE_URL = "https://api.textbee.dev/api/v1/gateway/send-sms";
/** Twilio: https://www.twilio.com/docs/messaging/api/message-resource#create-a-message-resource ({SID} se reemplaza). */
export const TWILIO_URL = "https://api.twilio.com/2010-04-01/Accounts/{SID}/Messages.json";
/**
 * SMSGate / SMS Gateway for Android (https://github.com/capcom6/android-sms-gateway), nube oficial gratuita.
 * Base: https://docs.sms-gate.app/integration/api/ · envío POST {base}/messages: https://docs.sms-gate.app/features/sending-messages/
 */
export const SMSGATE_URL_DEFECTO = "https://api.sms-gate.app/3rdparty/v1";
/** Largo máximo del SMS: 2 segmentos GSM-7 (153 + 153 = 306), con margen. */
export const SMS_MAX_CHARS = 300;
/** Horas que mira el aviso del día desde la corrida del cron (06:00 → hoy, esta noche y la madrugada). */
export const VENTANA_SMS_H = 24;
/** URL pública por defecto (la var URL_PUBLICA de wrangler.jsonc la reemplaza). */
export const URL_PUBLICA_DEFECTO = "https://nina-alerta.rodrigopianto2005.workers.dev";

/** Claves en el KV SUBS. */
export const SMS_PREFIJO = "sms:";
export const SMSLOG_PREFIJO = "smslog:";
export const LIMITE_PREFIJO = "rl:";
/** Límite de altas y bajas: por IP y por teléfono, por hora. */
export const LIMITE_POR_IP_H = 10;
export const LIMITE_POR_TELEFONO_H = 5;
/** Cuerpos de /api/suscribir y /api/baja: pequeños. */
export const MAX_SUSCRIBIR_BYTES = 4 * 1024;

export const PELIGROS = ["helada", "incendio", "viento", "aire_seco"] as const;
export type Peligro = (typeof PELIGROS)[number];

/** Nombres para el SMS (sin tildes; textoSms las quita igual). */
export const PELIGROS_SMS: Record<Peligro, string> = {
  helada: "Helada",
  incendio: "Riesgo de incendio",
  viento: "Viento fuerte",
  aire_seco: "Aire muy seco",
};
export const NIVELES_SMS = ["", "moderado", "alto", "extremo"];

/** Una acción por peligro y nivel: el mismo texto que app/engine/config.py (ACCIONES) y la web. */
export const ACCIONES_SMS: Record<Peligro, string[]> = {
  helada: [
    "",
    "noche fría: abriga a niños y mayores",
    "cubre o riega tus cultivos en la tarde y guarda a las crías",
    "helada fuerte: protege cultivos y animales, abriga a la familia",
  ],
  incendio: ["", "no dejes fuego sin vigilar", "no quemes rastrojo; ten agua a mano", "no hagas ninguna quema; si ves humo llama al 116"],
  viento: ["", "asegura techos livianos", "asegura techos y no hagas quemas", "evita las zonas altas y asegura techos"],
  aire_seco: ["", "toma más agua", "riega temprano y cuida a niños y mayores", "aire muy seco: riega temprano y evita el fuego"],
};
