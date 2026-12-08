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
