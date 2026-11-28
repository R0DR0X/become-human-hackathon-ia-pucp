// Niveles 0–3 y peligros del esquema pronostico-3km v1 (app/engine/README.md).
// Colores del diseño docs/design-spec (línea fina Moche). `tinta` = texto sobre el relleno; `texto` = color del
// nivel cuando se escribe sobre papel. Ambos cumplen 4.5:1 (tests/niveles.test.js).

export const PAPEL = "#fbf4e2";
export const CREMA = "#f3e6c4";
export const LINEA = "#a5361f";
export const TINTA = "#3d140d";

export const NIVELES = [
  { n: 0, nombre: "Sin aviso", accion: "sin aviso", relleno: "#f1e8cf", tinta: "#3d140d", texto: "#6b3a2c" },
  { n: 1, nombre: "Moderado", accion: "estar atento", relleno: "#e2b04a", tinta: "#3a2600", texto: "#7a5000" },
  { n: 2, nombre: "Alto", accion: "prepararse", relleno: "#c8642a", tinta: "#1f0a05", texto: "#9a4a1e" },
  { n: 3, nombre: "Extremo", accion: "actuar ya", relleno: "#a5361f", tinta: "#ffffff", texto: "#a5361f" },
];

export function nivel(n) {
  const i = Number.isFinite(n) ? Math.max(0, Math.min(3, Math.round(n))) : 0;
  return NIVELES[i];
}

export const PELIGROS = ["helada", "incendio", "viento", "aire_seco"];

// Acciones del productor: mismo texto que app/engine/config.py (ACCIONES), para que web y bot digan lo mismo.
export const PELIGRO_META = {
  helada: {
    nombre: "Helada",
    corto: "Helada",
    detalle: "aire a 2 °C o menos",
    icono: "M8 1v14M2 4.5l12 7M14 4.5l-12 7",
    titulo: ["", "Noche fría", "Helada", "Helada fuerte"],
    acciones: ["", "noche fría: abriga a niños y mayores", "cubre o riega tus cultivos en la tarde y guarda a las crías",
      "helada fuerte: protege cultivos y animales, abriga a la familia"],
    autoridad: ["Sin aviso", "Vigilar zonas altas", "Alertar a agencias agrarias y postas", "Activar el plan de heladas"],
  },
  incendio: {
    nombre: "Incendio",
    corto: "Incendio",
    detalle: "aire seco + viento",
    icono: "M8 1c1 3 4 4 4 8a4 4 0 0 1-8 0c0-2 1-3 2-4 0 2 1 3 2 3 0-3-1-4 0-7z",
    acciones: ["", "no dejes fuego sin vigilar", "no quemes rastrojo; ten agua a mano",
      "no hagas ninguna quema; si ves humo llama al 116"],
    autoridad: ["Sin aviso", "Vigilar quemas", "Suspender autorizaciones de quema", "Prohibir quemas y avisar a brigadas"],
  },
  viento: {
    nombre: "Viento fuerte",
    corto: "Viento",
    detalle: "desde 29 km/h (8 m/s)",
    icono: "M1 6h9a2 2 0 1 0-2-2M1 10h12a2 2 0 1 1-2 2",
    acciones: ["", "asegura techos livianos", "asegura techos y no hagas quemas", "evita las zonas altas y asegura techos"],
    autoridad: ["Sin aviso", "Avisar a transporte", "Revisar techos de escuelas y postas", "Cerrar accesos de montaña"],
  },
  aire_seco: {
    nombre: "Aire muy seco",
    corto: "Aire seco",
    detalle: "humedad bajo 40 %",
    icono: "M8 1C5 6 4 8 4 10a4 4 0 0 0 8 0c0-2-1-4-4-9z",
    acciones: ["", "toma más agua", "riega temprano y cuida a niños y mayores", "aire muy seco: riega temprano y evita el fuego"],
    autoridad: ["Sin aviso", "Recordar que no se quema", "Reforzar la prevención de quemas", "Reforzar prevención y vigilancia"],
  },
};

// Contraste WCAG 2.x entre dos colores #rrggbb.
function luminancia(hex) {
  const c = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255)
    .map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
  return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
}
export function contraste(a, b) {
  const x = luminancia(a), y = luminancia(b);
  return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05);
}
