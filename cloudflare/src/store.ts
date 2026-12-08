// Acceso a KV. FORECAST guarda la última publicación en tres claves (para no parsear 100 KB en cada lectura):
//   pronostico → pronostico.json tal cual (esquema pronostico-3km v1), lo sirve GET /api/pronostico
//   boletines  → {"emitido_local", "textos": {id: texto}}, lo usan /api/boletines y /api/boletin/:lugar
//   meta       → Meta (abajo): lugares publicados y la hora para saber si está fresco
// SUBS guarda una suscripción por teléfono: `sms:<+519XXXXXXXX>` → SuscripcionSms, con metadata {o} (el objetivo)
// para que el cron liste todo sin leer cada clave.
import { KV_BOLETINES, KV_ENVIO_PREFIJO, KV_META, KV_PRONOSTICO, SMS_PREFIJO } from "./config.ts";
import type { Objetivo, Pronostico } from "./alertas.ts";

export interface Lugar {
  id: string;
  nombre: string;
}

export interface Boletines {
  emitido_local: string;
  textos: Record<string, string>;
}

export interface Meta {
  /** `generado` del cuerpo publicado (hora UTC del envío del motor). */
  generado: string;
  /** `pronostico.generado_utc`: cuándo corrió el modelo; define si está fresco. */
  generado_utc: string;
  emitido_local: string;
  lugares: Lugar[];
  /** Claves de `boletines.textos` (lugares + "autoridades"). */
  boletines_ids: string[];
  /** Hora UTC en que el Worker recibió la publicación. */
  recibido: string;
}

export interface Publicacion {
  pronostico: Record<string, unknown> & { generado_utc: string; lugares: Lugar[] };
  boletines: Boletines;
  generado: string;
}

export interface Progreso {
  generado: string;
  cursor: string | null;
  completo: boolean;
  enviados: number;
  fallidos: number;
  omitidos: number;
}

export async function guardarPublicacion(kv: KVNamespace, pub: Publicacion, recibido: string): Promise<Meta> {
  const meta: Meta = {
    generado: pub.generado,
    generado_utc: pub.pronostico.generado_utc,
    emitido_local: pub.boletines.emitido_local,
    lugares: pub.pronostico.lugares.map((l) => ({ id: l.id, nombre: l.nombre })),
    boletines_ids: Object.keys(pub.boletines.textos),
    recibido,
  };
  const boletines: Boletines = { emitido_local: pub.boletines.emitido_local, textos: pub.boletines.textos };
  // Tres claves distintas: se pueden escribir a la vez (el límite de 1 escritura/s es por clave).
  await Promise.all([
    kv.put(KV_PRONOSTICO, JSON.stringify(pub.pronostico)),
    kv.put(KV_BOLETINES, JSON.stringify(boletines)),
    kv.put(KV_META, JSON.stringify(meta)),
  ]);
  return meta;
}

export function leerPronosticoStream(kv: KVNamespace): Promise<ReadableStream | null> {
  return kv.get(KV_PRONOSTICO, "stream");
}

export function leerBoletinesTexto(kv: KVNamespace): Promise<string | null> {
  return kv.get(KV_BOLETINES, "text");
}

export function leerBoletines(kv: KVNamespace): Promise<Boletines | null> {
  return kv.get<Boletines>(KV_BOLETINES, "json");
}

export function leerPronostico(kv: KVNamespace): Promise<Pronostico | null> {
  return kv.get<Pronostico>(KV_PRONOSTICO, "json");
}

export function leerMeta(kv: KVNamespace): Promise<Meta | null> {
  return kv.get<Meta>(KV_META, "json");
}

export interface SuscripcionSms {
  telefono: string;
  objetivo: Objetivo;
  /** Nombre visible: el lugar o "tu zona (cerca de X)". */
  nombre: string;
  /** Ubicación dada por el usuario (solo si eligió "usar mi ubicación"), redondeada a ~100 m. */
  ubicacion: { lat: number; lon: number } | null;
  consentimiento: { texto: string; fecha: string };
  desde: string;
  actualizado: string;
}

export interface SuscripcionListada {
  telefono: string;
  objetivo: Objetivo | null;
}

const claveSms = (telefono: string): string => `${SMS_PREFIJO}${telefono}`;

export function leerSuscripcionSms(kv: KVNamespace, telefono: string): Promise<SuscripcionSms | null> {
  return kv.get<SuscripcionSms>(claveSms(telefono), "json");
}

/** Crea o cambia la suscripción del teléfono (conserva `desde` si ya existía). */
export async function guardarSuscripcionSms(
  kv: KVNamespace,
  datos: Omit<SuscripcionSms, "desde" | "actualizado">,
  ahora: string,
): Promise<SuscripcionSms> {
  const previa = await leerSuscripcionSms(kv, datos.telefono);
  const sub: SuscripcionSms = { ...datos, desde: previa?.desde ?? ahora, actualizado: ahora };
  await kv.put(claveSms(datos.telefono), JSON.stringify(sub), { metadata: { o: datos.objetivo } });
  return sub;
}

export async function borrarSuscripcionSms(kv: KVNamespace, telefono: string): Promise<boolean> {
  const previa = await kv.get(claveSms(telefono));
  if (previa === null) return false;
  await kv.delete(claveSms(telefono));
  return true;
}

/** Una página de suscripciones en orden de clave; `cursor` null = no quedan más. */
export async function listarSuscripcionesSms(
  kv: KVNamespace,
  cursor: string | null,
  limite: number,
): Promise<{ items: SuscripcionListada[]; cursor: string | null }> {
  const r = await kv.list<{ o?: Objetivo }>({ prefix: SMS_PREFIJO, limit: limite, ...(cursor ? { cursor } : {}) });
  const items = r.keys.map((k) => ({ telefono: k.name.slice(SMS_PREFIJO.length), objetivo: k.metadata?.o ?? null }));
  return { items, cursor: r.list_complete ? null : r.cursor };
}

export function leerProgreso(kv: KVNamespace, fecha: string): Promise<Progreso | null> {
  return kv.get<Progreso>(`${KV_ENVIO_PREFIJO}${fecha}`, "json");
}

export async function guardarProgreso(kv: KVNamespace, fecha: string, p: Progreso): Promise<void> {
  await kv.put(`${KV_ENVIO_PREFIJO}${fecha}`, JSON.stringify(p), { expirationTtl: 3 * 24 * 3600 });
}
