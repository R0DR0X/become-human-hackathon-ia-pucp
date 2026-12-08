// Vista de autoridad: mapa de 3 km por peligro y hora, ranking de lugares (equivalente accesible del mapa),
// boletín de autoridades y detalle del lugar elegido.
import { CONFIG } from "./config.js";
import { cargarPronostico, cargarBoletines, decodificarArreglo, puedeDescomprimir } from "./datos.js";
import { NIVELES, PELIGROS, PELIGRO_META } from "./niveles.js";
import { ranking, resumenFranja, kmh, miles, temp, humedad } from "./resumen.js";
import { etiquetaHora, emitidoLocal } from "./tiempo.js";
import { el, etiquetaNivel, franja, ejeDias, avisoDatos } from "./ui.js";
import { crearMapa } from "./mapa.js";

const $ = (id) => document.getElementById(id);
const TITULOS = { helada: "Peligro de helada", incendio: "Peligro de incendio", viento: "Peligro de viento fuerte", aire_seco: "Peligro de aire muy seco" };
const RUMBOS = ["norte", "noreste", "este", "sureste", "sur", "suroeste", "oeste", "noroeste"];
const estado = { pron: null, origen: null, grillas: {}, peligro: "helada", h: 0, sel: null, mapa: null };

const leer = () => { try { return localStorage.getItem(CONFIG.claveLugar); } catch { return null; } };
const guardar = (id) => { try { localStorage.setItem(CONFIG.claveLugar, id); } catch { /* sin memoria */ } };

function icono(path) {
  const s = document.createElementNS($("greca").namespaceURI, "svg");
  s.setAttribute("width", "20"); s.setAttribute("height", "20"); s.setAttribute("viewBox", "0 0 16 16"); s.setAttribute("aria-hidden", "true");
  const p = document.createElementNS(s.namespaceURI, "path");
  p.setAttribute("d", path); p.setAttribute("fill", "none"); p.setAttribute("stroke", "#a5361f");
  p.setAttribute("stroke-width", "1.4"); p.setAttribute("stroke-linecap", "round");
  s.append(p);
  return s;
}

function cursor(h) {
  return el("span", { class: "cursor", style: `left: calc(${((h + 0.5) / 72) * 100}% - 1px)`, "aria-hidden": "true" });
}

function construirCapas() {
  const fs = $("peligros");
  for (const p of PELIGROS) {
    const pico = Math.max(...estado.pron.peligros[p].max_nivel_por_hora);
    const input = el("input", { type: "radio", name: "peligro", value: p, checked: p === estado.peligro,
      "aria-describedby": `pico-${p}` });
    input.addEventListener("change", () => { estado.peligro = p; render(); });
    fs.append(el("label", { class: "capa" }, input, icono(PELIGRO_META[p].icono),
      el("span", { class: "txt" }, PELIGRO_META[p].nombre, el("small", {}, PELIGRO_META[p].detalle),
        el("small", { class: "pico", id: `pico-${p}` }, "Pico: ", etiquetaNivel(pico, { corto: true })))));
  }
  fs.disabled = false;
}

/** Contenido del popup de un lugar: peor nivel en 72 h del peligro elegido, a qué hora, y nivel a la hora elegida. */
function popupLugar(l) {
  const H = estado.pron.horas_local;
  const n = l.horario.niveles[estado.peligro];
  const pico = Math.max(...n);
  const meta = PELIGRO_META[estado.peligro];
  return el("div", { class: "popup" },
    el("b", {}, `${l.nombre} · ${miles(l.elevacion_m)} m`),
    el("p", {}, `${meta.nombre}, peor en 72 h: `, etiquetaNivel(pico), pico > 0 ? ` (${etiquetaHora(H[n.indexOf(pico)])})` : ""),
    el("p", {}, `A la hora elegida: `, etiquetaNivel(n[estado.h])),
    pico > 0 ? el("p", { class: "act" }, `Acción: ${meta.autoridad[pico]}`) : null,
    el("a", { href: `/?lugar=${encodeURIComponent(l.id)}` }, "Ver como productor"));
}

function pintarMapa() {
  const g = estado.grillas[estado.peligro] || null;
  if (estado.mapa) {
    estado.mapa.pintar({ niveles: g, peligro: estado.peligro, h: estado.h, seleccionado: estado.sel, popup: popupLugar });
  }
  const cuando = etiquetaHora(estado.pron.horas_local[estado.h]);
  let texto = `${TITULOS[estado.peligro]}, ${cuando}.`;
  if (g) {
    const n = 70 * 35, base = estado.h * n;
    let con = 0, alto2 = 0;
    for (let k = 0; k < n; k++) { const v = g.datos[base + k]; if (v >= 1) con++; if (v >= 2) alto2++; }
    texto += ` ${Math.round((100 * con) / n)} % de las celdas de 3 km con aviso y ${Math.round((100 * alto2) / n)} % en alto o extremo.`;
  }
  $("mapa-sub").textContent = texto;
}

function pintarTabla() {
  const H = estado.pron.horas_local;
  $("col-ahora").textContent = etiquetaHora(H[estado.h]);
  $("tabla-cap").textContent = `${TITULOS[estado.peligro]}: lugares ordenados por el nivel más alto en 72 horas`;
  const filas = ranking(estado.pron, estado.peligro, estado.h).map((r) => {
    const sel = r.lugar.id === estado.sel;
    const boton = el("button", { type: "button", class: "nombre", "data-id": r.lugar.id, "aria-pressed": sel ? "true" : "false" }, r.lugar.nombre);
    boton.addEventListener("click", () => elegir(r.lugar.id, true));
    return el("tr", { class: sel ? "sel" : null },
      el("th", { scope: "row" }, boton, el("span", { class: "act" }, PELIGRO_META[estado.peligro].autoridad[r.pico])),
      el("td", {}, etiquetaNivel(r.ahora)),
      el("td", { class: "num" }, etiquetaNivel(r.pico), r.pico > 0 ? el("span", { class: "act" }, etiquetaHora(H[r.horaPico])) : null));
  });
  $("filas").replaceChildren(...filas);
}

function pintarDetalle() {
  const l = estado.pron.lugares.find((x) => x.id === estado.sel);
  const d = $("detalle");
  if (!l) { d.hidden = true; return; }
  const H = estado.pron.horas_local, h = estado.h, o = l.horario;
  const rumbo = RUMBOS[Math.round(o.viento_dir_deg[h] / 45) % 8];
  const niveles = o.niveles[estado.peligro];
  const fr = el("div", { class: "fr" }, franja(niveles, resumenFranja(niveles, H, PELIGRO_META[estado.peligro].nombre)), cursor(h));
  d.replaceChildren(
    el("h3", { id: "detalle-t" }, `${l.nombre} · ${miles(l.elevacion_m)} m`),
    el("p", {}, `${etiquetaHora(H[h])}: ${temp(o.T_C[h])}, humedad ${humedad(o.HR[h])}, viento ${kmh(o.viento_ms[h])} km/h del ${rumbo}.`),
    fr, ejeDias(H),
    el("div", { class: "acciones" }, el("a", { class: "btn ghost", href: `/?lugar=${encodeURIComponent(l.id)}` }, `Ver ${l.nombre} como productor`)));
  d.hidden = false;
  $("ir-productor").href = `/?lugar=${encodeURIComponent(l.id)}`;
}

function pintarTiempo() {
  const H = estado.pron.horas_local;
  const txt = etiquetaHora(H[estado.h]);
  $("hora-txt").textContent = txt;
  $("hora").setAttribute("aria-valuetext", txt);
  const mx = estado.pron.peligros[estado.peligro].max_nivel_por_hora;
  $("tmax").replaceChildren(franja(mx, `Máximo en la grilla por hora. ${resumenFranja(mx, H, TITULOS[estado.peligro])}`), cursor(estado.h));
}

function render() {
  $("mapa-t").textContent = TITULOS[estado.peligro];
  pintarTiempo();
  pintarMapa();
  pintarTabla();
  pintarDetalle();
}

function elegir(id, enfocar) {
  estado.sel = id;
  guardar(id);
  render();
  if (enfocar) {
    document.querySelector(`.nombre[data-id="${id}"]`)?.focus();
    estado.mapa?.abrir(id);
  }
}

function pintarBoletin(b) {
  const caja = $("boletin");
  const texto = b && b.textos && b.textos.autoridades;
  if (!texto) {
    caja.replaceChildren(el("p", { class: "meta" }, "El boletín no está disponible ahora. La tabla de abajo usa el mismo pronóstico."));
    return;
  }
  const lineas = texto.split("\n").filter((x) => x.trim());
  caja.replaceChildren(...lineas.map((ln, i) => {
    if (i === 0) return el("p", { class: "meta" }, ln);
    if (i === 1) return el("p", { class: "meta" }, ln);
    if (/^\s+/.test(ln)) return el("p", { class: "sub" }, ln.trim());
    const m = ln.match(/^([^:]{2,40}):\s(.*)$/);
    return m ? el("p", {}, el("b", {}, `${m[1]}:`), ` ${m[2]}`) : el("p", {}, ln);
  }));
}

function peligroInicial(pron) {
  let mejor = PELIGROS[0], max = -1;
  for (const p of PELIGROS) {
    const m = Math.max(...pron.peligros[p].max_nivel_por_hora);
    if (m > max) { max = m; mejor = p; }
  }
  return mejor;
}

async function decodificarGrillas() {
  if (!puedeDescomprimir()) {
    throw new Error("Este navegador no puede abrir el mapa (le falta DecompressionStream). La tabla de lugares tiene la misma información.");
  }
  const pares = await Promise.all(PELIGROS.map(async (p) => [p, await decodificarArreglo(estado.pron.peligros[p].niveles_grilla)]));
  estado.grillas = Object.fromEntries(pares);
}

async function iniciar() {
  const boletines = cargarBoletines().then((r) => r.datos).catch(() => null);
  let r;
  try {
    r = await cargarPronostico();
  } catch (e) {
    $("fresco").textContent = "No pudimos cargar el pronóstico.";
    $("sin-mapa").hidden = false;
    $("sin-mapa").textContent = "No pudimos cargar el pronóstico. Revisa la conexión y recarga la página; no se muestran datos viejos.";
    $("filas").replaceChildren(el("tr", {}, el("td", { colspan: "3" }, "Sin datos.")));
    $("boletin").replaceChildren(el("p", { class: "meta" }, "Sin boletín: no se pudo cargar el pronóstico."));
    console.error(e);
    return;
  }
  const pron = r.datos;
  Object.assign(estado, { pron, origen: r.origen, peligro: peligroInicial(pron) });
  const mx = pron.peligros[estado.peligro].max_nivel_por_hora;
  estado.h = Math.max(0, mx.indexOf(Math.max(...mx)));
  const ids = pron.lugares.map((l) => l.id);
  const guardado = leer();
  estado.sel = ids.includes(guardado) ? guardado : ranking(pron, estado.peligro, estado.h)[0].lugar.id;

  const aviso = avisoDatos(r.origen, pron.generado_utc);
  // replaceChildren() turns null into the text "null", so the optional notice is only appended when present.
  $("fresco").replaceChildren("Pronóstico emitido ", el("b", {}, emitidoLocal(pron.generado_utc)), " · válido 72 h", el("br"),
    `GFS ${pron.fuente?.proveedor ? `de ${pron.fuente.proveedor.split(" ")[0]} ` : ""}· modelo Become Human, celdas de 3 km`,
    ...(aviso ? [el("br"), el("span", { role: "status" }, aviso)] : []));

  try {
    await decodificarGrillas();
  } catch (e) {
    $("sin-mapa").hidden = false;
    $("sin-mapa").textContent = e.message;
  }

  construirCapas();
  const rango = $("hora");
  rango.max = String(pron.horas_local.length - 1);
  rango.value = String(estado.h);
  rango.disabled = false;
  rango.addEventListener("input", () => { estado.h = Number(rango.value); render(); });
  $("tdias").replaceChildren(ejeDias(pron.horas_local));
  try {
    estado.mapa = crearMapa($("mapa"), { grilla: pron.grilla, lugares: pron.lugares, alElegir: (id) => elegir(id, false) });
    new ResizeObserver(() => estado.mapa.invalidar()).observe($("mapa-caja"));
  } catch (e) {
    $("sin-mapa").hidden = false;
    $("sin-mapa").textContent = `${e.message} La tabla de lugares tiene la misma información.`;
  }
  render();
  pintarBoletin(await boletines);
}

iniciar();
