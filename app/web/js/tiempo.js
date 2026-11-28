// Fechas y horas. El JSON trae horas locales de Perú ("2026-11-28T14:00-05:00"); se leen como texto para no
// depender de la zona horaria del navegador.

const DIAS = ["domingo", "lunes", "martes", "miércoles", "jueves", "viernes", "sábado"];
const DIAS_CORTOS = ["dom", "lun", "mar", "mié", "jue", "vie", "sáb"];
const MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"];
const PERU_MS = -5 * 3600 * 1000;

const mayus = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const dos = (n) => String(n).padStart(2, "0");

/** "2026-11-28T14:00-05:00" → {fecha: "2026-11-28", hora: 14, hhmm: "14:00"} */
export function leerHora(iso) {
  return { fecha: iso.slice(0, 10), hora: Number(iso.slice(11, 13)), hhmm: iso.slice(11, 16) };
}

function diaSemana(fecha) {
  const [y, m, d] = fecha.split("-").map(Number);
  return new Date(Date.UTC(y, m - 1, d)).getUTCDay();
}
function diaMes(fecha) {
  return Number(fecha.slice(8, 10));
}
function sumarDias(fecha, n) {
  const [y, m, d] = fecha.split("-").map(Number);
  return new Date(Date.UTC(y, m - 1, d + n)).toISOString().slice(0, 10);
}

/** Fecha de hoy en Perú (UTC−5) para un instante en ms. */
export function fechaPeru(ahoraMs = Date.now()) {
  return new Date(ahoraMs + PERU_MS).toISOString().slice(0, 10);
}

/** "hoy" | "mañana" | "el lunes 30" */
export function diaRelativo(fecha, hoy) {
  if (fecha === hoy) return "hoy";
  if (fecha === sumarDias(hoy, 1)) return "mañana";
  return `el ${DIAS[diaSemana(fecha)]} ${diaMes(fecha)}`;
}

/** "Sáb 28" */
export function diaCorto(fecha) {
  return `${mayus(DIAS_CORTOS[diaSemana(fecha)])} ${diaMes(fecha)}`;
}
/** "sáb 28 nov" */
export function diaConMes(fecha) {
  return `${DIAS_CORTOS[diaSemana(fecha)]} ${diaMes(fecha)} ${MESES[Number(fecha.slice(5, 7)) - 1]}`;
}

/** "Sáb 28 · 14:00" */
export function etiquetaHora(iso) {
  const t = leerHora(iso);
  return `${diaCorto(t.fecha)} · ${t.hhmm}`;
}

/** generado_utc "2026-11-28T19:09:42Z" → "sáb 28 nov, 14:09" (hora de Perú) */
export function emitidoLocal(utc) {
  const d = new Date(Date.parse(utc) + PERU_MS);
  const fecha = d.toISOString().slice(0, 10);
  return `${diaConMes(fecha)}, ${dos(d.getUTCHours())}:${dos(d.getUTCMinutes())}`;
}

/** Horas transcurridas desde generado_utc. */
export function horasDesde(utc, ahoraMs = Date.now()) {
  return (ahoraMs - Date.parse(utc)) / 3600000;
}
