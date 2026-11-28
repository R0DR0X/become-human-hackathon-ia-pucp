// Ayudas de DOM compartidas. Se arma con nodos (textContent), nunca con innerHTML de datos.
import { NIVELES } from "./niveles.js";
import { marcasDias } from "./resumen.js";
import { emitidoLocal, horasDesde } from "./tiempo.js";
import { CONFIG } from "./config.js";

/** el("p", {class: "x", "aria-label": "…"}, "texto", nodo, …) */
export function el(tag, attrs = {}, ...hijos) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") n.className = v;
    else if (k === "style") n.setAttribute("style", v);
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const h of hijos.flat()) if (h !== null && h !== undefined && h !== false) n.append(h);
  return n;
}

/** Tres puntos de nivel (forma además de color). Decorativo: el nivel va siempre escrito al lado. */
export function puntos(n) {
  const s = el("span", { class: `dots tx${n}`, "aria-hidden": "true" });
  for (let i = 1; i <= 3; i++) s.append(el("i", { class: i <= n ? "on" : null }));
  return s;
}

/** Etiqueta "●●○ 2 Alto". */
export function etiquetaNivel(n, { corto = false } = {}) {
  const nv = NIVELES[n];
  return el("span", { class: `lv tx${n}` }, puntos(n), corto || n === 0 ? nv.nombre : `${n} ${nv.nombre}`);
}

/** Franja de 72 celdas; `resumen` es su texto equivalente (role=img). */
export function franja(niveles, resumen) {
  const s = el("div", { class: "strip", role: "img", "aria-label": resumen });
  for (const n of niveles) s.append(el("i", { class: `l${n}` }));
  return s;
}

/** Eje de días alineado a la franja (grid de 72 columnas). */
export function ejeDias(horasLocal) {
  const eje = el("div", { class: "axis", "aria-hidden": "true" });
  for (const m of marcasDias(horasLocal)) {
    eje.append(el("span", { style: `grid-column: ${m.indice + 1} / span ${m.largo}` }, m.largo >= 14 ? m.etiqueta : m.largo >= 4 ? m.etiqueta.split(" ")[0] : ""));
  }
  return eje;
}

/** Leyenda de niveles 1–3. */
export function leyenda() {
  return el("ul", { class: "key", "aria-label": "Niveles" },
    [1, 2, 3].map((n) => el("li", {}, el("i", { class: `l${n}` }), `${n} ${NIVELES[n].nombre}`)));
}

/** Aviso si los datos vienen del respaldo estático o están viejos; null si todo está al día. */
export function avisoDatos(origen, generadoUtc, ahoraMs = Date.now()) {
  const viejo = horasDesde(generadoUtc, ahoraMs);
  const partes = [];
  if (origen === "respaldo") partes.push("Vista previa con datos guardados, no con el servicio en línea.");
  if (viejo > CONFIG.horasDesactualizado) {
    partes.push(`Este pronóstico se hizo el ${emitidoLocal(generadoUtc)} (hace ${Math.round(viejo)} h); puede estar desactualizado.`);
  }
  return partes.length ? partes.join(" ") : null;
}
