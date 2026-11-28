// Mapa de peligros en canvas: 70 filas × 35 columnas de 3 km. Fila 0 = sur (abajo), columna 0 = oeste (izquierda).
import { NIVELES, LINEA, PAPEL, TINTA } from "./niveles.js";

const CONTORNOS_M = [4000, 5000];

/**
 * Dibuja el mapa y devuelve {lugarEn(x, y)} para elegir lugares con clic.
 * op: {niveles: {datos, forma} | null, h, elevacion: {datos} | null, lugares, seleccionado, ancho, alto}
 */
export function dibujarMapa(canvas, op) {
  const filas = 70, columnas = 35;
  const dpr = Math.min(3, globalThis.devicePixelRatio || 1);
  // celda fraccionaria para llenar el espacio; los bordes se ajustan a píxeles del dispositivo (sin costuras)
  const celda = Math.max(4, Math.floor(Math.min(op.ancho / columnas, op.alto / filas) * 4) / 4);
  const W = Math.round(celda * columnas), H = Math.round(celda * filas);
  const px = (k) => Math.round(k * celda * dpr) / dpr;
  canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
  canvas.style.width = `${W}px`; canvas.style.height = `${H}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = PAPEL;
  ctx.fillRect(0, 0, W, H);
  const y = (f) => px(filas - 1 - f); // borde superior de la fila f

  if (op.niveles) {
    const base = op.h * filas * columnas;
    for (let f = 0; f < filas; f++) {
      for (let c = 0; c < columnas; c++) {
        const n = op.niveles.datos[base + f * columnas + c];
        ctx.fillStyle = NIVELES[Math.min(3, n)].relleno;
        ctx.fillRect(px(c), y(f), px(c + 1) - px(c), y(f - 1) - y(f));
      }
    }
  }
  // retícula fina de 3 km
  ctx.strokeStyle = "rgba(165, 54, 31, .12)";
  ctx.lineWidth = 0.5;
  ctx.beginPath();
  for (let c = 1; c < columnas; c++) { ctx.moveTo(px(c), 0); ctx.lineTo(px(c), H); }
  for (let f = 1; f < filas; f++) { ctx.moveTo(0, px(f)); ctx.lineTo(W, px(f)); }
  ctx.stroke();

  // curvas de nivel de 4 000 y 5 000 m como bordes de celda (relieve real de la grilla)
  if (op.elevacion) {
    const E = op.elevacion.datos;
    ctx.strokeStyle = LINEA;
    ctx.globalAlpha = 0.45;
    ctx.lineWidth = Math.max(1, celda / 9);
    ctx.beginPath();
    for (const nivel of CONTORNOS_M) {
      for (let f = 0; f < filas; f++) {
        for (let c = 0; c < columnas; c++) {
          const a = E[f * columnas + c] >= nivel;
          if (c + 1 < columnas && a !== (E[f * columnas + c + 1] >= nivel)) {
            ctx.moveTo(px(c + 1), y(f)); ctx.lineTo(px(c + 1), y(f - 1));
          }
          if (f + 1 < filas && a !== (E[(f + 1) * columnas + c] >= nivel)) {
            ctx.moveTo(px(c), y(f)); ctx.lineTo(px(c + 1), y(f));
          }
        }
      }
    }
    ctx.stroke();
    ctx.globalAlpha = 1;
  }

  // lugares: punto + nombre con halo; etiquetas sin pisarse (derecha, izquierda, arriba, abajo)
  const fs = Math.max(10, Math.min(13, celda * 1.15));
  ctx.font = `700 ${fs}px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif`;
  ctx.textBaseline = "middle";
  const puestos = [], marcas = [];
  const orden = [...op.lugares].sort((a, b) => (a.id === op.seleccionado ? -1 : b.id === op.seleccionado ? 1 : 0));
  for (const l of orden) {
    const lx = (l.columna + 0.5) * celda, py = (filas - l.fila - 0.5) * celda;
    marcas.push({ id: l.id, x: lx, y: py });
    const w = ctx.measureText(l.nombre).width, h = fs + 2, r = 7;
    const cand = [[lx + r, py - h / 2], [lx - r - w, py - h / 2], [lx - w / 2, py - r - h], [lx - w / 2, py + r]];
    let caja = null;
    for (const [x0, y0] of cand) {
      const k = { x0, y0, x1: x0 + w, y1: y0 + h };
      const dentro = k.x0 >= 2 && k.x1 <= W - 2 && k.y0 >= 2 && k.y1 <= H - 2;
      if (dentro && !puestos.some((p) => k.x0 < p.x1 && k.x1 > p.x0 && k.y0 < p.y1 && k.y1 > p.y0)) { caja = k; break; }
    }
    if (!caja) {
      const x0 = lx + w + r > W ? lx - r - w : lx + r;
      caja = { x0, y0: py - h / 2, x1: x0 + w, y1: py + h / 2 };
    }
    puestos.push(caja);
    const sel = l.id === op.seleccionado;
    ctx.beginPath();
    ctx.arc(lx, py, sel ? 6 : 4, 0, 2 * Math.PI);
    ctx.fillStyle = sel ? TINTA : PAPEL;
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = TINTA;
    ctx.stroke();
    if (sel) { ctx.beginPath(); ctx.arc(lx, py, 10, 0, 2 * Math.PI); ctx.lineWidth = 2; ctx.stroke(); }
    ctx.lineJoin = "round";
    ctx.lineWidth = 3.5;
    ctx.strokeStyle = PAPEL;
    ctx.strokeText(l.nombre, caja.x0, (caja.y0 + caja.y1) / 2);
    ctx.fillStyle = TINTA;
    ctx.fillText(l.nombre, caja.x0, (caja.y0 + caja.y1) / 2);
  }

  return {
    celda,
    lugarEn(x, yy) {
      let mejor = null, dmin = Math.max(14, celda * 1.5);
      for (const m of marcas) {
        const d = Math.hypot(m.x - x, m.y - yy);
        if (d < dmin) { dmin = d; mejor = m.id; }
      }
      return mejor;
    },
  };
}
