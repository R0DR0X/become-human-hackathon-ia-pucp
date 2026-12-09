// Validación del cuerpo de POST /api/publicar, el que arma app/engine/publicar.py:
//   {"pronostico": <pronostico.json, esquema pronostico-3km v1>, "boletines": {"emitido_local", "textos"},
//    "generado": "YYYY-MM-DDTHH:MM:SSZ"}
// Revisa la forma que usan la web, el bot y el cron; la validación completa del esquema la hace el motor
// (outputs.validate) antes de enviar.
import { ID_LUGAR_RE } from "./config.ts";
import type { Lugar, Publicacion } from "./store.ts";

export type Resultado = { ok: true; valor: Publicacion } | { ok: false; error: string };

const GENERADO_RE = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$/;
const ISO_UTC_RE = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:\d{2})$/;

function esObjeto(x: unknown): x is Record<string, unknown> {
  return typeof x === "object" && x !== null && !Array.isArray(x);
}

function textoNoVacio(x: unknown): x is string {
  return typeof x === "string" && x.trim().length > 0;
}

function fechaValida(s: string, re: RegExp): boolean {
  return re.test(s) && Number.isFinite(Date.parse(s));
}

function validarPronostico(p: unknown): string | null {
  if (!esObjeto(p)) return "falta 'pronostico' o no es un objeto";
  if (p["esquema"] !== "pronostico-3km") return "pronostico.esquema debe ser 'pronostico-3km'";
  if (p["version"] !== 1) return "pronostico.version debe ser 1";
  const gen = p["generado_utc"];
  if (typeof gen !== "string" || !fechaValida(gen, ISO_UTC_RE)) return "pronostico.generado_utc debe ser una fecha ISO 8601 UTC";
  const hu = p["horas_utc"];
  const hl = p["horas_local"];
  if (!Array.isArray(hu) || hu.length === 0 || !hu.every((h) => typeof h === "string")) {
    return "pronostico.horas_utc debe ser una lista no vacía de textos";
  }
  if (!Array.isArray(hl) || hl.length !== hu.length) return "pronostico.horas_local debe tener el mismo largo que horas_utc";
  if (!esObjeto(p["grilla"])) return "falta pronostico.grilla";
  if (!esObjeto(p["peligros"]) || Object.keys(p["peligros"]).length === 0) return "falta pronostico.peligros";
  const lugares = p["lugares"];
  if (!Array.isArray(lugares) || lugares.length === 0) return "pronostico.lugares debe ser una lista no vacía";
  const vistos = new Set<string>();
  for (const [i, l] of lugares.entries()) {
    if (!esObjeto(l)) return `pronostico.lugares[${i}] no es un objeto`;
    const id = l["id"];
    if (typeof id !== "string" || !ID_LUGAR_RE.test(id)) return `pronostico.lugares[${i}].id inválido (minúsculas, dígitos y _)`;
    if (vistos.has(id)) return `pronostico.lugares[${i}].id repetido: ${id}`;
    vistos.add(id);
    if (!textoNoVacio(l["nombre"])) return `pronostico.lugares[${i}].nombre debe ser un texto no vacío`;
  }
  return null;
}

function validarBoletines(b: unknown): string | null {
  if (!esObjeto(b)) return "falta 'boletines' o no es un objeto";
  if (!textoNoVacio(b["emitido_local"])) return "boletines.emitido_local debe ser un texto no vacío";
  const tx = b["textos"];
  if (!esObjeto(tx) || Object.keys(tx).length === 0) return "boletines.textos debe ser un objeto no vacío";
  for (const [k, v] of Object.entries(tx)) {
    if (!ID_LUGAR_RE.test(k)) return `boletines.textos: clave inválida '${k.slice(0, 50)}'`;
    if (!textoNoVacio(v)) return `boletines.textos.${k} debe ser un texto no vacío`;
  }
  return null;
}

export function validarPublicacion(cuerpo: unknown): Resultado {
  if (!esObjeto(cuerpo)) return { ok: false, error: "el cuerpo debe ser un objeto JSON {pronostico, boletines, generado}" };
  const gen = cuerpo["generado"];
  if (typeof gen !== "string" || !fechaValida(gen, GENERADO_RE)) {
    return { ok: false, error: "'generado' debe ser una hora UTC con formato YYYY-MM-DDTHH:MM:SSZ" };
  }
  const ep = validarPronostico(cuerpo["pronostico"]);
  if (ep) return { ok: false, error: ep };
  const eb = validarBoletines(cuerpo["boletines"]);
  if (eb) return { ok: false, error: eb };
  const pronostico = cuerpo["pronostico"] as Publicacion["pronostico"];
  const tx = (cuerpo["boletines"] as { textos: Record<string, string> }).textos;
  const sinBoletin = pronostico.lugares.filter((l: Lugar) => !(l.id in tx)).map((l: Lugar) => l.id);
  if (sinBoletin.length > 0) return { ok: false, error: `faltan boletines para: ${sinBoletin.slice(0, 10).join(", ")}` };
  return {
    ok: true,
    valor: { pronostico, boletines: cuerpo["boletines"] as Publicacion["boletines"], generado: gen },
  };
}
