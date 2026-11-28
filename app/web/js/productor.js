// Vista del productor: un lugar, el peor aviso, la ventana de quema, franjas de 72 h y el bot de Telegram.
// Solo usa lugares[] del JSON: no necesita descomprimir grillas.
import { CONFIG } from "./config.js";
import { cargarPronostico } from "./datos.js";
import { NIVELES, PELIGROS, PELIGRO_META } from "./niveles.js";
import { peorAviso, titular, filasQuema, resumenFranja, miles } from "./resumen.js";
import { fechaPeru, emitidoLocal } from "./tiempo.js";
import { el, puntos, etiquetaNivel, franja, ejeDias, leyenda, avisoDatos } from "./ui.js";

const $ = (id) => document.getElementById(id);
const estado = { pron: null, origen: null, lugarId: null };

function leerGuardado() {
  try { return localStorage.getItem(CONFIG.claveLugar); } catch { return null; }
}
function guardar(id) {
  try { localStorage.setItem(CONFIG.claveLugar, id); } catch { /* modo privado: sin memoria */ }
}

function lugarInicial(pron) {
  const ids = pron.lugares.map((l) => l.id);
  const url = new URLSearchParams(location.search).get("lugar");
  for (const c of [url, leerGuardado(), "huaraz"]) if (c && ids.includes(c)) return c;
  return ids[0];
}

const check = () => {
  const s = document.createElementNS(document.querySelector("nav.tabs svg").namespaceURI, "svg");
  s.setAttribute("width", "20"); s.setAttribute("height", "20"); s.setAttribute("viewBox", "0 0 20 20"); s.setAttribute("aria-hidden", "true");
  s.innerHTML = '<circle cx="10" cy="10" r="8" fill="none" stroke="#a5361f" stroke-width="1.6"/><path d="M6 10.5l2.6 2.6L14 7.5" fill="none" stroke="#a5361f" stroke-width="1.8" stroke-linecap="round"/>';
  return s;
};

function pintarAlerta(lugar, t) {
  const nv = NIVELES[t.nivel];
  const nivelTxt = t.nivel === 0 ? "Sin aviso · todo tranquilo" : `Nivel ${t.nivel} de 3 · ${nv.nombre} · ${nv.accion}`;
  $("alerta-nivel").className = `lvl tx${t.nivel}`;
  $("alerta-nivel").replaceChildren(puntos(t.nivel), nivelTxt);
  $("alerta-t").textContent = t.titulo;
  $("alerta-sub").textContent = t.sub;
  $("alerta-acciones").replaceChildren(...t.acciones.map((a) => el("li", {}, check(), a)));

  const med = $("medidor");
  med.setAttribute("aria-label", t.nivel === 0 ? "Sin aviso" : `Nivel ${t.nivel} de 3: ${nv.nombre}`);
  // se llena de abajo hacia arriba, con el color del nivel
  [...med.children].forEach((i, k) => { i.className = 2 - k < t.nivel ? `l${t.nivel}` : ""; });
  $("valor-etq").textContent = t.etiquetaValor;
  $("valor-num").textContent = t.valor;
  $("valor").hidden = false;
}

function pintarQuema(lugar, hoy) {
  const filas = filasQuema(lugar, hoy, estado.pron.horas_local);
  $("quema").replaceChildren(...(filas.length ? filas.map((f) => el("li", { class: f.ok ? "ok" : "no" },
    el("span", { class: "mk", "aria-hidden": "true" }, f.ok ? "✓" : "✕"),
    el("span", {}, el("b", {}, f.titulo), el("span", { class: "d" }, f.detalle)))) :
    [el("li", { class: "no" }, el("span", {}, el("b", {}, "Sin horas de luz en este pronóstico.")))]));
}

function pintarFranjas(lugar) {
  const H = estado.pron.horas_local;
  const cont = $("franjas");
  cont.replaceChildren();
  for (const p of PELIGROS) {
    const niveles = lugar.horario.niveles[p];
    cont.append(el("div", { class: "n" }, PELIGRO_META[p].corto),
      franja(niveles, resumenFranja(niveles, H, PELIGRO_META[p].nombre)));
  }
  cont.append(el("div"), ejeDias(H));
  cont.parentElement.querySelector(".key")?.remove();
  cont.after(leyenda());
}

function pintarBot(lugar) {
  const url = CONFIG.telegramBotUrl;
  if (url) {
    $("bot").replaceChildren(el("a", { class: "btn", href: `${url}?start=${encodeURIComponent(lugar.id)}` }, "Avisarme por Telegram"));
    $("bot-nota").textContent = `Cada mañana te llega el boletín de ${lugar.nombre}. Puedes salirte cuando quieras.`;
  } else {
    $("bot").replaceChildren(el("button", { class: "btn", type: "button", "aria-disabled": "true", "aria-describedby": "bot-nota" }, "Avisarme por Telegram"));
    $("bot-nota").textContent = "El bot de Telegram estará listo pronto; mientras tanto, revisa esta página cada mañana.";
  }
}

function pintarLista() {
  const lista = $("lista-lugares");
  lista.replaceChildren(...estado.pron.lugares.map((l) => {
    const a = peorAviso(l);
    const b = el("button", { type: "submit", value: l.id, "aria-current": l.id === estado.lugarId ? "true" : null },
      el("span", {}, l.nombre, " ", el("small", {}, `${miles(l.elevacion_m)} m`)),
      el("span", { class: "lv" }, etiquetaNivel(a.nivel, { corto: true }), a.nivel ? el("span", {}, PELIGRO_META[a.peligro].corto) : null));
    return el("li", {}, b);
  }));
}

function render() {
  const pron = estado.pron;
  const lugar = pron.lugares.find((l) => l.id === estado.lugarId);
  const hoy = fechaPeru();
  document.title = `Nina Alerta · ${lugar.nombre}`;
  $("donde").replaceChildren(el("b", {}, lugar.nombre), ` · ${miles(lugar.elevacion_m)} m · pronóstico del ${emitidoLocal(pron.generado_utc)}`);
  pintarAlerta(lugar, titular(peorAviso(lugar), lugar, hoy, pron.horas_local));
  pintarQuema(lugar, hoy);
  pintarFranjas(lugar);
  pintarBot(lugar);
  const aviso = avisoDatos(estado.origen, pron.generado_utc);
  $("aviso-datos").hidden = !aviso;
  $("aviso-datos").textContent = aviso || "";
  $("pie-modelo").textContent = `Pronóstico de 3 km con nuestro modelo (Become Human) sobre el GFS más reciente${pron.fuente?.proveedor ? ` de ${pron.fuente.proveedor.split(" ")[0]}` : ""}, emitido el ${emitidoLocal(pron.generado_utc)}. No incluye lluvias ni huaicos: para eso, sigue los avisos de SENAMHI.`;
}

function mostrarError(e) {
  $("alerta-t").textContent = "No pudimos cargar el pronóstico";
  $("donde").textContent = "Sin datos por ahora.";
  $("medidor").setAttribute("aria-label", "Sin datos");
  document.querySelectorAll(".panel, .cta").forEach((s) => { s.hidden = true; });
  const err = $("error");
  err.hidden = false;
  err.replaceChildren("Revisa tu conexión e inténtalo de nuevo. No se mostró ningún aviso viejo.",
    el("br"), el("button", { class: "btn ghost", type: "button", onclick: () => location.reload() }, "Reintentar"));
  console.error(e);
}

async function iniciar() {
  let r;
  try { r = await cargarPronostico(); } catch (e) { mostrarError(e); return; }
  estado.pron = r.datos;
  estado.origen = r.origen;
  estado.lugarId = lugarInicial(r.datos);

  const dlg = $("dlg-lugar");
  const cambiar = $("cambiar");
  cambiar.disabled = false;
  cambiar.addEventListener("click", () => { pintarLista(); dlg.showModal(); dlg.querySelector('[aria-current="true"]')?.focus(); });
  dlg.addEventListener("close", () => {
    const id = dlg.returnValue;
    if (id && id !== "cerrar" && estado.pron.lugares.some((l) => l.id === id)) {
      estado.lugarId = id;
      guardar(id);
      render();
    }
    dlg.returnValue = "";
    cambiar.focus();
  });
  render();
}

iniciar();
