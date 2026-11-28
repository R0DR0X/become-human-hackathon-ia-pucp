// Constantes del Worker. Los límites salen del contrato de T35 (odd/tasks/model-iteration.md) y de app/engine.

/** Cuerpo de POST /api/publicar: se acepta si pesa menos de 5 MB (sin `--campos` pesa ~100 KB). */
export const MAX_PUBLICAR_BYTES = 5_000_000;
/** Las actualizaciones de Telegram son pequeñas; más que esto no es una actualización válida. */
export const MAX_WEBHOOK_BYTES = 256 * 1024;
/** El cron solo envía si el pronóstico tiene menos de estas horas. */
export const FRESCURA_MAX_H = 30;
/** Límite de Telegram para el texto de un mensaje. */
export const TELEGRAM_MAX_CHARS = 4096;
/** Pausa entre mensajes del cron (Telegram: ~30 mensajes/s en total, 1/s por chat). */
export const PAUSA_ENTRE_MENSAJES_MS = 50;
/** Mensajes por corrida del cron si la variable MAX_ENVIOS_POR_CORRIDA falta o no es válida. */
export const MAX_ENVIOS_DEFECTO = 40;
/** Reintentos totales por corrida tras un 429 de Telegram (cada uno es un subrequest más). */
export const MAX_REINTENTOS_POR_CORRIDA = 5;
/** Espera máxima tras un 429 antes de reintentar una vez. */
export const MAX_ESPERA_429_S = 10;

/** Ids de lugar del motor (app/engine/places.py): minúsculas, dígitos y guion bajo. */
export const ID_LUGAR_RE = /^[a-z0-9_]{1,40}$/;
/** Clave del boletín para municipalidades y defensa civil en `boletines.textos`. */
export const ID_AUTORIDADES = "autoridades";
export const NOMBRE_AUTORIDADES = "Autoridades (resumen de la región)";

/** Claves en el KV FORECAST. */
export const KV_PRONOSTICO = "pronostico";
export const KV_BOLETINES = "boletines";
export const KV_META = "meta";
export const KV_ENVIO_PREFIJO = "envio:";
/** Prefijo de las claves en el KV SUBS: `chat:<chat_id>`. */
export const SUB_PREFIJO = "chat:";

export const CACHE_LECTURA = "public, max-age=300";
export const CACHE_NINGUNO = "no-store";
