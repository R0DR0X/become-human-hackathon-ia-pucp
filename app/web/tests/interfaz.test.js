// Invariantes de la interfaz encontrados en la auditoría con Playwright (N9): estado de carga visible, objetivos
// táctiles de 44 px, un solo botón principal antes de elegir lugar y ejemplos de búsqueda que existen en los datos.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { normalizarBusqueda } from "../js/ubicacion.js";

const leer = (p) => readFileSync(new URL(`../${p}`, import.meta.url), "utf8");
const index = leer("index.html");
const productorCss = leer("css/productor.css");
const autoridadCss = leer("css/autoridad.css");

/** min-height (px) declarado en la regla cuyo selector es exactamente `selector`, o 0. */
function minAlto(css, selector) {
  const esc = selector.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const m = css.match(new RegExp(`(?:^|[}\\n])\\s*${esc}\\s*\\{([^}]*)\\}`));
  const v = m && m[1].match(/min-height:\s*(\d+)px/);
  return v ? Number(v[1]) : 0;
}

test("los ejemplos del buscador son lugares que existen en los datos", () => {
  const datos = JSON.parse(leer("data/pronostico.json"));
  const nombres = datos.lugares.map((l) => normalizarBusqueda(l.nombre));
  const ejemplos = index.match(/id="buscar"[^>]*placeholder="Ej\.:\s*([^"]+)"/)[1].split(",").map((s) => normalizarBusqueda(s.trim()));
  for (const e of ejemplos) assert.ok(nombres.some((n) => n.includes(e)), `"${e}" no está en la lista de lugares`);
});

test("mientras carga, la vista del productor dice que está cargando", () => {
  const msg = index.match(/<p[^>]*id="ubicacion-msg"[^>]*>([^<]*)<\/p>/);
  assert.ok(msg, "falta #ubicacion-msg");
  assert.doesNotMatch(msg[0], /\shidden[\s>]/, "el mensaje de carga debe verse antes de que llegue el pronóstico");
  assert.match(msg[1], /Cargando/);
});

test("antes de elegir lugar, el formulario de SMS no compite con 'Usar mi ubicación'", () => {
  assert.match(productorCss, /body:not\(\.con-lugar\)\s+#form-sms\s*>\s*:not\(#sms-lugar\)\s*\{\s*display:\s*none/);
});

test("objetivos táctiles de al menos 44 px", () => {
  assert.ok(minAlto(productorCss, ".enlace-mapa") >= 44, "productor .enlace-mapa");
  assert.ok(minAlto(autoridadCss, ".seg a") >= 44, "autoridad .seg a");
  assert.ok(minAlto(autoridadCss, ".nombre") >= 44, "autoridad .nombre (tabla)");
  assert.ok(minAlto(autoridadCss, ".timebar input") >= 44, "autoridad deslizador de hora");
  assert.ok(minAlto(autoridadCss, ".leaflet-touch .leaflet-bar a") >= 44, "autoridad zoom del mapa");
});
