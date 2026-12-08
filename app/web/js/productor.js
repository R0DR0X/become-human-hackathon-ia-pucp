// Vista del productor: "¿Dónde estás?" (ubicación del teléfono o lista de lugares) → "Cómo te va a ir" hoy, esta
// noche y mañana, con una tarjeta por peligro (color + icono + palabra + una acción), y el alta de avisos por SMS.
import { CONFIG } from "./config.js";
import { cargarPronostico, decodificarArreglo, puedeDescomprimir } from "./datos.js";
import { NIVELES, PELIGROS, PELIGRO_META } from "./niveles.js";
import { filasQuema, miles } from "./resumen.js";
import { fechaPeru, emitidoLocal } from "./tiempo.js";
import { el, puntos, avisoDatos } from "./ui.js";
import {
  celdaMasCercana, lugarMasCercano, nivelesCelda, indiceAhora, periodos, tarjetas, normalizarTelefono, normalizarBusqueda,
} from "./ubicacion.js";

const $ = (id) => document.getElementById(id);
const CLAVE_UBICACION = "nina-alerta:ubicacion";
const CLAVE_PRONOSTICO = "nina-alerta:pronostico";
const SVG = "http://www.w3.org/2000/svg";

/** estado.sel: {tipo: "lugar", id} | {tipo: "celda", lat, lon, fila, columna} */
const estado = { pron: null, origen: null, sel: null, grillas: null };

const guardarLocal = (k, v) => { try { localStorage.setItem(k, v); } catch { /* modo privado */ } };
const leerLocal = (k) => { try { return localStorage.getItem(k); } catch { return null; } };
const borrarLocal = (k) => { try { localStorage.removeItem(k); } catch { /* nada */ } };

function icono(peligro) {
  const s = document.createElementNS(SVG, "svg");
  s.setAttribute("viewBox", "0 0 16 16");
  s.setAttribute("aria-hidden", "true");
  const p = document.createElementNS(SVG, "path");
  p.setAttribute("d", PELIGRO_META[peligro].icono);
  p.setAttribute("fill", "none");
  p.setAttribute("stroke", "currentColor");
  p.setAttribute("stroke-width", "1.6");
  p.setAttribute("stroke-linecap", "round");
  p.setAttribute("stroke-linejoin", "round");
  s.append(p);
  return s;
}

function mensaje(id, texto, tipo = "info") {
  const m = $(id);
  m.hidden = !texto;
  m.className = `mensaje ${tipo}`;
  m.textContent = texto || "";
}

// ---------------------------------------------------------------- lista de lugares

function pintarLista(filtro = "") {
  const q = normalizarBusqueda(filtro);
  const lugares = estado.pron.lugares.filter((l) => !q || normalizarBusqueda(l.nombre).includes(q));
  $("lista-lugares").replaceChildren(...(lugares.length ? lugares.map((l) => el("li", {},
    el("button", {
      type: "button", class: "lugar", "aria-current": estado.sel?.tipo === "lugar" && estado.sel.id === l.id ? "true" : null,
      onclick: () => elegir({ tipo: "lugar", id: l.id }),
    }, el("span", {}, l.nombre), el("small", {}, `${miles(l.elevacion_m)} m`)))) :
    [el("li", { class: "vacio" }, "No encontramos ese lugar. Prueba con otro nombre.")]));
}

// ---------------------------------------------------------------- ubicación

async function grillas() {
  if (estado.grillas) return estado.grillas;
  const out = {};
  for (const p of PELIGROS) {
    const arr = estado.pron.peligros[p]?.niveles_grilla;
    if (arr) out[p] = await decodificarArreglo(arr);
  }
  estado.grillas = out;
  return out;
}

function fueraDeCobertura(lat, lon) {
  const cerca = lugarMasCercano(estado.pron.lugares, lat, lon);
  mensaje("ubicacion-msg", `Tu ubicación está fuera de la zona que cubrimos (Callejón de Huaylas y Conchucos, Áncash)` +
    (cerca ? `; el lugar más cercano es ${cerca.lugar.nombre}, a ${Math.round(cerca.km)} km` : "") +
    ". Elige un lugar de la lista.", "alerta");
  // Sin foco en el buscador: en el teléfono abriría el teclado y taparía este mensaje.
  $("ubicacion-msg").scrollIntoView({ block: "nearest" });
}

function usarUbicacion() {
  if (!("geolocation" in navigator)) {
    mensaje("ubicacion-msg", "Este navegador no puede darnos tu ubicación. Elige tu lugar en la lista.", "alerta");
    return;
  }
  const btn = $("usar-ubicacion");
  btn.disabled = true;
  mensaje("ubicacion-msg", "Buscando tu ubicación…");
  navigator.geolocation.getCurrentPosition((pos) => {
    btn.disabled = false;
    const { latitude: lat, longitude: lon } = pos.coords;
    const celda = celdaMasCercana(estado.pron.grilla, lat, lon);
    if (!celda) { fueraDeCobertura(lat, lon); return; }
    mensaje("ubicacion-msg", "");
    elegir({ tipo: "celda", lat, lon, ...celda });
  }, (err) => {
    btn.disabled = false;
    const motivo = err.code === 1 ? "No diste permiso para usar tu ubicación." :
      err.code === 3 ? "Tu ubicación tardó demasiado." : "No pudimos obtener tu ubicación.";
    mensaje("ubicacion-msg", `${motivo} Elige tu lugar en la lista.`, "alerta");
  }, { enableHighAccuracy: false, timeout: 15000, maximumAge: 600000 });
}

// ---------------------------------------------------------------- resultado

async function nivelesDeSeleccion() {
  const sel = estado.sel;
  const lugares = estado.pron.lugares;
  if (sel.tipo === "lugar") {
    const lugar = lugares.find((l) => l.id === sel.id);
    return { lugar, niveles: lugar.horario.niveles, referencia: el("span", {}, el("b", {}, lugar.nombre), ` · ${miles(lugar.elevacion_m)} m`) };
  }
  const cerca = lugarMasCercano(lugares, sel.lat, sel.lon);
  const elev = estado.pron.grilla.elevacion_m;
  let niveles;
  if (puedeDescomprimir()) {
    try { niveles = nivelesCelda(await grillas(), sel.fila, sel.columna); } catch { niveles = null; }
  }
  if (!niveles) {
    // Sin DecompressionStream: se usa el lugar con nombre más cercano.
    return { lugar: cerca.lugar, niveles: cerca.lugar.horario.niveles,
      referencia: el("span", {}, el("b", {}, `Cerca de ${cerca.lugar.nombre}`), " (este navegador no puede abrir el mapa de 3 km)") };
  }
  let metros = null;
  if (elev) {
    try {
      estado.elev ??= await decodificarArreglo(elev);
      const e = estado.elev;
      metros = e.datos[sel.fila * e.forma[e.forma.length - 1] + sel.columna];
    } catch { /* sin altura */ }
  }
  const km = Math.round(cerca.km);
  return { lugar: cerca.lugar, niveles, referencia: el("span", {}, el("b", {}, "Tu zona de 3 km"),
    metros ? ` · ${miles(metros)} m` : "", ` · ${km <= 1 ? "en" : `a ${km} km de`} ${cerca.lugar.nombre}`) };
}

function tarjeta(t) {
  const meta = PELIGRO_META[t.peligro];
  const nv = NIVELES[t.nivel];
  return el("li", { class: `tarjeta n${t.nivel}` },
    el("span", { class: `ico l${t.nivel}` }, icono(t.peligro)),
    el("div", {},
      el("p", { class: "que" }, el("b", {}, meta.nombre), " · ", el("span", { class: `palabra tx${t.nivel}` }, puntos(t.nivel), ` ${nv.nombre}`),
        el("span", { class: "hora" }, ` desde las ${t.hora}`)),
      el("p", { class: "accion" }, meta.acciones[t.nivel].charAt(0).toUpperCase() + meta.acciones[t.nivel].slice(1) + ".")));
}

function periodo(p, niveles, horas) {
  const ts = tarjetas(niveles, p, horas);
  const conPeligro = ts.filter((t) => t.nivel > 0);
  const sin = ts.filter((t) => t.nivel === 0).map((t) => PELIGRO_META[t.peligro].corto.toLowerCase());
  const cuerpo = conPeligro.length ? el("ul", { class: "tarjetas" }, conPeligro.map(tarjeta)) :
    el("p", { class: "tranquilo" }, el("span", { class: "ok-ico", "aria-hidden": "true" }, "✓"), "Tranquilo: sin peligros.");
  return el("section", { class: "periodo", "aria-label": p.titulo },
    el("h3", {}, p.titulo),
    cuerpo,
    conPeligro.length && sin.length ? el("p", { class: "sin" }, `Sin peligro de ${sin.join(", ")}.`) : null);
}

async function render() {
  const pron = estado.pron;
  const { lugar, niveles, referencia } = await nivelesDeSeleccion();
  const hoy = fechaPeru();
  const horas = pron.horas_local;
  const ps = periodos(horas, hoy, indiceAhora(horas, Date.now()));
  $("pron-t").textContent = estado.sel.tipo === "lugar" ? `Cómo te va a ir en ${lugar.nombre}` : "Cómo te va a ir en tu zona";
  $("referencia").replaceChildren(referencia, ` · pronóstico del ${emitidoLocal(pron.generado_utc)}`);
  $("periodos").replaceChildren(...ps.map((p) => periodo(p, niveles, horas)));

  const filas = filasQuema(lugar, hoy, horas);
  $("quema-t").textContent = estado.sel.tipo === "lugar" ? "¿Puedo quemar rastrojo?" : `¿Puedo quemar rastrojo? (en ${lugar.nombre})`;
  $("quema").replaceChildren(...(filas.length ? filas.map((f) => el("li", { class: f.ok ? "ok" : "no" },
    el("span", { class: "mk", "aria-hidden": "true" }, f.ok ? "✓" : "✕"),
    el("span", {}, el("b", {}, f.titulo), el("span", { class: "d" }, f.detalle)))) :
    [el("li", { class: "no" }, el("span", {}, el("b", {}, "Sin horas de luz en este pronóstico.")))]));

  const aviso = avisoDatos(estado.origen, pron.generado_utc);
  $("aviso-datos").hidden = !aviso;
  $("aviso-datos").textContent = aviso || "";
  document.title = `Nina Alerta · ${estado.sel.tipo === "lugar" ? lugar.nombre : "Tu zona"}`;
  $("sms-lugar").textContent = estado.sel.tipo === "lugar" ? `Avisos para ${lugar.nombre}.` : `Avisos para tu zona de 3 km (cerca de ${lugar.nombre}).`;
  $("pronostico").hidden = false;
  document.body.classList.add("con-lugar");
}

async function elegir(sel, { enfocar = true } = {}) {
  estado.sel = sel;
  if (sel.tipo === "lugar") {
    guardarLocal(CONFIG.claveLugar, sel.id);
    borrarLocal(CLAVE_UBICACION);
  } else {
    guardarLocal(CLAVE_UBICACION, JSON.stringify({ lat: sel.lat, lon: sel.lon }));
  }
  $("buscar").value = "";
  document.body.classList.remove("cambiando");
  pintarLista();
  await render();
  if (enfocar) $("pronostico").focus();
}

function seleccionInicial() {
  const pron = estado.pron;
  const ids = pron.lugares.map((l) => l.id);
  const url = new URLSearchParams(location.search).get("lugar");
  if (url && ids.includes(url)) return { tipo: "lugar", id: url };
  try {
    const u = JSON.parse(leerLocal(CLAVE_UBICACION) || "null");
    if (u && Number.isFinite(u.lat) && Number.isFinite(u.lon)) {
      const celda = celdaMasCercana(pron.grilla, u.lat, u.lon);
      if (celda) return { tipo: "celda", lat: u.lat, lon: u.lon, ...celda };
    }
  } catch { /* nada guardado */ }
  const id = leerLocal(CONFIG.claveLugar);
  return id && ids.includes(id) ? { tipo: "lugar", id } : null;
}

// ---------------------------------------------------------------- SMS

async function suscribirSms(ev) {
  ev.preventDefault();
  const tel = normalizarTelefono($("telefono").value);
  if (!estado.sel) { mensaje("sms-msg", "Primero elige tu lugar o usa tu ubicación (arriba).", "alerta"); $("donde-t").scrollIntoView(); return; }
  if (!tel) { mensaje("sms-msg", "Escribe un celular de 9 dígitos que empiece con 9 (por ejemplo 987 654 321).", "alerta"); $("telefono").focus(); return; }
  if (!$("consentimiento").checked) { mensaje("sms-msg", "Marca la casilla para aceptar recibir los SMS.", "alerta"); $("consentimiento").focus(); return; }
  const cuerpo = { telefono: tel, consentimiento: true, ...(estado.sel.tipo === "lugar" ? { lugar: estado.sel.id } : { lat: estado.sel.lat, lon: estado.sel.lon }) };
  const btn = $("sms-enviar");
  btn.disabled = true;
  mensaje("sms-msg", "Enviando…");
  try {
    const r = await fetch(CONFIG.api.suscribir, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(cuerpo) });
    const d = await r.json().catch(() => ({}));
    if (r.ok && d.ok) {
      mensaje("sms-msg", `Listo: te avisaremos por SMS al ${d.telefono} para ${d.nombre}.` +
        (d.proveedor === "simulado" ? " (Demo: el envío de SMS está en modo de prueba.)" : " Te llegará un SMS de confirmación."), "ok");
      $("form-sms").reset();
    } else {
      mensaje("sms-msg", d.error || "No pudimos registrarte. Inténtalo de nuevo.", "alerta");
    }
  } catch {
    mensaje("sms-msg", "Sin conexión: no pudimos registrarte. Inténtalo cuando tengas señal.", "alerta");
  } finally {
    btn.disabled = false;
  }
}

// ---------------------------------------------------------------- inicio

async function cargar() {
  try {
    const r = await cargarPronostico();
    guardarLocal(CLAVE_PRONOSTICO, JSON.stringify(r.datos));
    return r;
  } catch (e) {
    // Sin conexión: el último pronóstico guardado en este teléfono.
    const guardado = leerLocal(CLAVE_PRONOSTICO);
    if (guardado) return { datos: JSON.parse(guardado), origen: "respaldo" };
    throw e;
  }
}

function mostrarError(e) {
  const err = $("error");
  err.hidden = false;
  err.replaceChildren("No pudimos cargar el pronóstico. Revisa tu conexión e inténtalo de nuevo.",
    el("br"), el("button", { class: "btn ghost", type: "button", onclick: () => location.reload() }, "Reintentar"));
  console.error(e);
}

async function iniciar() {
  $("form-sms").addEventListener("submit", suscribirSms);
  let r;
  try { r = await cargar(); } catch (e) { mensaje("ubicacion-msg", ""); mostrarError(e); return; }
  mensaje("ubicacion-msg", "");
  estado.pron = r.datos;
  estado.origen = r.origen;

  const btn = $("usar-ubicacion");
  if (!window.isSecureContext || !("geolocation" in navigator)) {
    $("razon").textContent = "Este navegador no puede darnos tu ubicación: elige tu lugar en la lista.";
  } else {
    btn.disabled = false;
    btn.addEventListener("click", usarUbicacion);
  }
  const buscar = $("buscar");
  buscar.disabled = false;
  buscar.addEventListener("input", () => pintarLista(buscar.value));
  buscar.addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); $("lista-lugares").querySelector("button")?.click(); }
  });
  $("cambiar").addEventListener("click", () => {
    document.body.classList.add("cambiando");
    $("donde").scrollIntoView({ block: "start" });
    // Foco en la pregunta (no en el buscador): en el teléfono no se abre el teclado y se ven las dos opciones.
    $("donde-t").focus({ preventScroll: true });
  });
  pintarLista();
  const sel = seleccionInicial();
  if (sel) await elegir(sel, { enfocar: false });
}

iniciar();
