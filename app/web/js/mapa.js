// Mapa de autoridad con Leaflet 1.9 (vendor/leaflet, global L) sobre OpenStreetMap: la grilla de 70 × 35 celdas
// de 3 km es una imagen (L.imageOverlay) que se vuelve a pintar al cambiar de peligro u hora, sin rehacer el mapa.
// Fila 0 = sur, columna 0 = oeste.
import { NIVELES } from "./niveles.js";

const OSM = {
  url: "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
  attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
};
const TOPO = {
  url: "https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png",
  attribution: 'Mapa: &copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>, SRTM · estilo &copy; <a href="https://opentopomap.org">OpenTopoMap</a> (CC-BY-SA)',
};
/** Transparencia por nivel: sin aviso no tapa el mapa base. */
const ALFA = [0, 150, 175, 200];

function rgb(hex) {
  return [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
}

/** Bordes de la grilla (medio paso afuera de los centros de celda extremos). */
export function limitesGrilla(grilla) {
  const { lat, lon } = grilla;
  const dLat = (lat[lat.length - 1] - lat[0]) / (lat.length - 1) / 2;
  const dLon = (lon[lon.length - 1] - lon[0]) / (lon.length - 1) / 2;
  return [[lat[0] - dLat, lon[0] - dLon], [lat[lat.length - 1] + dLat, lon[lon.length - 1] + dLon]];
}

/**
 * Pinta los niveles de la hora h en un canvas de columnas × filas (un píxel por celda, el norte arriba) y lo
 * devuelve como data URL para la imagen superpuesta.
 */
function imagenNiveles(canvas, niveles, h, filas, columnas) {
  canvas.width = columnas;
  canvas.height = filas;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(columnas, filas);
  const colores = NIVELES.map((n) => rgb(n.relleno));
  const base = h * filas * columnas;
  for (let f = 0; f < filas; f++) {
    const y = filas - 1 - f;
    for (let c = 0; c < columnas; c++) {
      const n = Math.min(3, niveles.datos[base + f * columnas + c]);
      const k = (y * columnas + c) * 4;
      const [r, g, b] = colores[n];
      img.data[k] = r; img.data[k + 1] = g; img.data[k + 2] = b; img.data[k + 3] = ALFA[n];
    }
  }
  ctx.putImageData(img, 0, 0);
  return canvas.toDataURL("image/png");
}

/**
 * Crea el mapa en `contenedor`. op: {grilla, lugares, alElegir(id)}. Devuelve
 * {pintar({niveles, peligro, h, seleccionado, popup(lugar) → nodo}), abrir(id), invalidar()}.
 */
export function crearMapa(contenedor, op) {
  const L = globalThis.L;
  if (!L) throw new Error("No se pudo cargar la biblioteca del mapa (Leaflet).");
  const filas = op.grilla.lat.length, columnas = op.grilla.lon.length;
  const limites = limitesGrilla(op.grilla);
  const mapa = L.map(contenedor, { zoomSnap: 0.25, scrollWheelZoom: true, attributionControl: true });
  mapa.attributionControl.setPrefix('<a href="https://leafletjs.com">Leaflet</a>');
  const osm = L.tileLayer(OSM.url, { attribution: OSM.attribution, maxZoom: 18, subdomains: "abc" }).addTo(mapa);
  const topo = L.tileLayer(TOPO.url, { attribution: TOPO.attribution, maxZoom: 17, subdomains: "abc" });

  const canvas = document.createElement("canvas");
  const capa = L.imageOverlay("data:image/gif;base64,R0lGODlhAQABAAAAACw=", limites,
    { opacity: 1, interactive: false, className: "capa-peligro" }).addTo(mapa);
  const borde = L.rectangle(limites, { color: "#3d140d", weight: 1.5, dashArray: "6 4", fill: false, interactive: false }).addTo(mapa);
  L.control.layers({ "Calles (OpenStreetMap)": osm, "Relieve (OpenTopoMap)": topo },
    { "Peligro (celdas de 3 km)": capa, "Zona cubierta": borde }, { collapsed: true }).addTo(mapa);
  L.control.scale({ imperial: false }).addTo(mapa);

  const leyenda = L.control({ position: "bottomright" });
  leyenda.onAdd = () => {
    const d = L.DomUtil.create("div", "leyenda-mapa");
    d.innerHTML = NIVELES.slice(1).map((n) =>
      `<span><i style="background:${n.relleno}"></i>${n.n} ${n.nombre}</span>`).join("") + "<span><i class=\"l0\"></i>Sin aviso</span>";
    return d;
  };
  leyenda.addTo(mapa);

  const marcas = new Map();
  for (const l of op.lugares) {
    const m = L.circleMarker([l.lat, l.lon], { radius: 7, color: "#3d140d", weight: 2, fillColor: "#fbf4e2", fillOpacity: 1 })
      .bindTooltip(l.nombre, { direction: "right", offset: [8, 0], className: "etq-lugar" })
      .bindPopup("", { minWidth: 200 })
      .on("click", () => op.alElegir(l.id))
      .addTo(mapa);
    marcas.set(l.id, { m, l });
  }
  mapa.fitBounds(limites, { padding: [10, 10] });

  let ultimo = null;
  return {
    mapa,
    pintar({ niveles, peligro, h, seleccionado, popup }) {
      if (niveles) {
        const clave = `${peligro}:${h}`;
        if (clave !== ultimo) { capa.setUrl(imagenNiveles(canvas, niveles, h, filas, columnas)); ultimo = clave; }
      }
      for (const { m, l } of marcas.values()) {
        const sel = l.id === seleccionado;
        m.setStyle({ radius: sel ? 10 : 7, fillColor: sel ? "#3d140d" : "#fbf4e2", weight: sel ? 3 : 2 });
        if (sel) m.bringToFront();
        m.setPopupContent(popup(l));
      }
    },
    abrir(id) {
      const x = marcas.get(id);
      if (x) { mapa.panTo(x.m.getLatLng()); x.m.openPopup(); }
    },
    invalidar() { mapa.invalidateSize(); },
  };
}

