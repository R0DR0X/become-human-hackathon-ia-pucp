// Lógica pura (sin DOM): titulares del productor, ventana de quema, resúmenes de franjas y ranking de autoridad.
import { NIVELES, PELIGROS, PELIGRO_META } from "./niveles.js";
import { leerHora, diaRelativo, diaCorto } from "./tiempo.js";

const mayus = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const frase = (s) => mayus(s) + ".";

/** −4 °C con signo menos tipográfico. */
export function temp(v) {
  const n = Math.round(v);
  return `${n === 0 ? 0 : n}`.replace("-", "−") + " °C";
}
/** Humedad redondeada hacia abajo: "HR < 30 %" nunca se lee "30 %". */
export const humedad = (v) => `${Math.floor(v)} %`;
export const kmh = (ms) => Math.round(ms * 3.6);
/** 2750 → "2 750" con espacio duro. */
export function miles(n) {
  return String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, "\u00a0");
}

/** El aviso más alto de las 72 h del lugar; a igual nivel, el más temprano. */
export function peorAviso(lugar) {
  let mejor = { nivel: 0 };
  for (const dia of lugar.dias) {
    for (const p of PELIGROS) {
      const pe = dia.peor[p];
      if (!pe) continue;
      const antes = mejor.nivel === pe.nivel && mejor.dia && mejor.dia.fecha === dia.fecha && pe.hora_local < mejor.peor.hora_local;
      if (pe.nivel > mejor.nivel || antes) mejor = { peligro: p, nivel: pe.nivel, dia, peor: pe };
    }
  }
  return mejor;
}

function maxNivel(lugar, p) {
  return Math.max(0, ...lugar.dias.map((d) => (d.peor[p] ? d.peor[p].nivel : 0)));
}

/** Titular, bajada, valor del héroe y acciones simples para el productor. */
export function titular(aviso, lugar, hoy, horasLocal) {
  const celda = `en la celda de 3 km de ${lugar.nombre} (${miles(lugar.elevacion_m)} m)`;
  if (!aviso || aviso.nivel === 0) {
    const T = lugar.horario.T_C;
    let i = 0;
    for (let k = 1; k < T.length; k++) if (T[k] < T[i]) i = k;
    const t = leerHora(horasLocal[i]);
    return {
      nivel: 0, peligro: null,
      titulo: "Sin avisos en las próximas 72 horas",
      sub: `La mínima será de ${temp(T[i])} ${diaRelativo(t.fecha, hoy)} a las ${t.hhmm}, ${celda}.`,
      valor: temp(T[i]), etiquetaValor: "mínima",
      acciones: ["Nada especial: buen día para la chacra."],
    };
  }
  const { peligro, nivel, dia, peor } = aviso;
  const meta = PELIGRO_META[peligro];
  const cuando = diaRelativo(dia.fecha, hoy);
  const nombreNivel = NIVELES[nivel].nombre.toLowerCase();
  let titulo, valor, etiquetaValor;
  if (peligro === "helada") {
    valor = temp(peor.valor); etiquetaValor = "mínima";
    titulo = `${meta.titulo[nivel]} ${cuando}: ${valor} a las ${peor.hora_valor}`;
  } else if (peligro === "viento") {
    valor = `${kmh(peor.valor)} km/h`; etiquetaValor = "viento";
    titulo = `Viento fuerte ${cuando}: hasta ${valor} a las ${peor.hora_valor}`;
  } else {
    valor = humedad(peor.valor); etiquetaValor = "humedad";
    titulo = peligro === "incendio"
      ? `Peligro ${nombreNivel} de incendio ${cuando}: humedad de ${valor} a las ${peor.hora_valor}`
      : `Aire muy seco ${cuando}: humedad de ${valor} a las ${peor.hora_valor}`;
  }
  const sub = `Desde las ${peor.hora_local}, ${celda}.` + (peligro === "helada" ? " Más arriba hace más frío." : "");
  const otros = PELIGROS.filter((p) => p !== peligro)
    .map((p) => ({ p, n: maxNivel(lugar, p) })).filter((x) => x.n > 0).sort((a, b) => b.n - a.n);
  const acciones = [meta.acciones[nivel], ...otros.map((x) => PELIGRO_META[x.p].acciones[x.n])].map(frase);
  return { nivel, peligro, titulo, sub, valor, etiquetaValor, acciones };
}

/** Filas de "¿Puedo quemar rastrojo?" para los 3 primeros días con horas de luz. */
export function filasQuema(lugar, hoy, horasLocal) {
  let consejo = true;
  return lugar.dias.filter((d) => d.horas_de_dia > 0).slice(0, 3).map((d) => {
    const rel = mayus(diaRelativo(d.fecha, hoy));
    if (d.ventana_quema.length) {
      const tramos = d.ventana_quema.map(([a, b]) => `de ${a} a ${b}`).join(" y ");
      const detalle = consejo ? "Viento suave y aire húmedo. Ten agua a la mano y avisa a tus vecinos." : "Viento suave y aire húmedo.";
      consejo = false;
      return { fecha: d.fecha, ok: true, titulo: `${rel}, mejor ${tramos}`, detalle };
    }
    const inc = d.peor.incendio;
    let detalle;
    if (inc && inc.nivel >= 1) {
      detalle = `Peligro ${NIVELES[inc.nivel].nombre.toLowerCase()} de incendio: la humedad baja a ${humedad(inc.valor)} a las ${inc.hora_valor}.`;
    } else {
      let vmax = -Infinity, hrmin = Infinity, n = 0;
      horasLocal.forEach((iso, i) => {
        const t = leerHora(iso);
        if (t.fecha !== d.fecha || t.hora < 7 || t.hora > 16) return;
        n++;
        vmax = Math.max(vmax, lugar.horario.viento_ms[i]);
        hrmin = Math.min(hrmin, lugar.horario.HR[i]);
      });
      const partes = [];
      if (vmax >= 4) partes.push(`el viento llega a ${kmh(vmax)} km/h`);
      if (hrmin < 40) partes.push(`la humedad baja a ${humedad(hrmin)}`);
      if (partes.length) {
        detalle = `De día ${partes.join(" y ")}: ` + (vmax >= 4 ? "el fuego se escapa fácil." : "el pasto seco prende fácil.");
      } else {
        detalle = n < 2 ? "Ya no quedan horas de día seguras." : "No hay dos horas seguidas seguras de día.";
      }
    }
    return { fecha: d.fecha, ok: false, titulo: `${rel}, no quemes`, detalle };
  });
}

function horaFin(horasLocal, i) {
  if (i < horasLocal.length) return leerHora(horasLocal[i]).hhmm;
  const h = (leerHora(horasLocal[horasLocal.length - 1]).hora + 1) % 24;
  return `${String(h).padStart(2, "0")}:00`;
}

/** Texto equivalente de una franja de 72 niveles: tramos contiguos con el mismo nivel ≥ 1. */
export function resumenFranja(niveles, horasLocal, nombre, maxTramos = 6) {
  const tramos = [];
  for (let i = 0; i < niveles.length;) {
    const n = niveles[i];
    let j = i + 1;
    while (j < niveles.length && niveles[j] === n) j++;
    if (n > 0) tramos.push({ n, i, j });
    i = j;
  }
  if (!tramos.length) return `${nombre}: sin aviso en las 72 horas.`;
  const partes = tramos.slice(0, maxTramos).map((t) => {
    const a = leerHora(horasLocal[t.i]);
    return `${NIVELES[t.n].nombre.toLowerCase()} ${diaCorto(a.fecha).toLowerCase()} de ${a.hhmm} a ${horaFin(horasLocal, t.j)}`;
  });
  const resto = tramos.length - maxTramos;
  return `${nombre}: ${partes.join("; ")}${resto > 0 ? `; y ${resto} tramos más` : ""}.`;
}

/** Inicio, etiqueta y largo (en horas) de cada día local dentro de las 72 h. */
export function marcasDias(horasLocal) {
  const out = [];
  horasLocal.forEach((iso, i) => {
    const f = leerHora(iso).fecha;
    if (!out.length || out[out.length - 1].fecha !== f) out.push({ fecha: f, indice: i, etiqueta: diaCorto(f), largo: 0 });
    out[out.length - 1].largo++;
  });
  return out;
}

/** Lugares por peor nivel en 72 h (luego hora del pico, nivel a la hora elegida y nombre). */
export function ranking(pronostico, peligro, h) {
  return pronostico.lugares.map((lugar) => {
    const n = lugar.horario.niveles[peligro];
    const pico = Math.max(...n);
    return { lugar, pico, horaPico: n.indexOf(pico), ahora: n[h] };
  }).sort((a, b) => b.pico - a.pico || (a.pico > 0 ? a.horaPico - b.horaPico : 0) || b.ahora - a.ahora ||
    a.lugar.nombre.localeCompare(b.lugar.nombre, "es"));
}
