// Ubicación → celda de 3 km, lugar más cercano, tramos del día y tarjetas por peligro.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  celdaMasCercana, lugarMasCercano, nivelesCelda, indiceAhora, periodos, tarjetas, normalizarTelefono, normalizarBusqueda,
} from "../js/ubicacion.js";

const muestra = JSON.parse(readFileSync(new URL("./fixtures/pronostico-2026-11-28.json", import.meta.url), "utf8"));

test("celdaMasCercana: cada lugar cae en su fila/columna; fuera de la grilla → null", () => {
  for (const l of muestra.lugares) {
    assert.deepEqual(celdaMasCercana(muestra.grilla, l.lat_pixel, l.lon_pixel), { fila: l.fila, columna: l.columna }, l.id);
  }
  assert.equal(celdaMasCercana(muestra.grilla, -12.05, -77.04), null);
  assert.equal(celdaMasCercana(muestra.grilla, -9.5, -78.5), null);
  assert.equal(celdaMasCercana(muestra.grilla, NaN, -77.5), null);
});

test("lugarMasCercano: una plaza da su propio lugar a 0 km", () => {
  const c = lugarMasCercano(muestra.lugares, -9.528, -77.528);
  assert.equal(c.lugar.id, "huaraz");
  assert.ok(c.km < 0.01);
  assert.ok(lugarMasCercano(muestra.lugares, -9.6, -77.5).km > 5);
});

test("nivelesCelda lee H × F × C en orden C", () => {
  const datos = new Uint8Array(2 * 2 * 3).map((_, i) => i % 4);
  const g = { helada: { datos, forma: [2, 2, 3] } };
  assert.deepEqual(nivelesCelda(g, 1, 2), { helada: [datos[5], datos[11]] });
});

test("periodos: hoy de día, esta noche, mañana; madrugada al inicio", () => {
  const horas = [];
  for (let h = 0; h < 48; h++) {
    const d = new Date(Date.UTC(2026, 11, 8, 14 + h));
    horas.push(`${d.toISOString().slice(0, 13)}:00-05:00`);
  }
  const ps = periodos(horas, "2026-12-08");
  assert.deepEqual(ps.map((p) => [p.titulo, p.desde, p.hasta]), [["Hoy", 0, 4], ["Esta noche", 4, 16], ["Mañana", 16, 28]]);
  const madrugada = periodos(horas, "2026-12-09", 12);
  assert.deepEqual(madrugada.map((p) => p.titulo), ["Esta madrugada", "Hoy", "Esta noche"]);
});

test("indiceAhora: hora en curso; datos viejos → 0", () => {
  const h = ["2026-12-08T05:00-05:00", "2026-12-08T06:00-05:00", "2026-12-08T07:00-05:00"];
  assert.equal(indiceAhora(h, Date.parse("2026-12-08T06:30-05:00")), 1);
  assert.equal(indiceAhora(h, Date.parse("2026-12-20T06:30-05:00")), 0);
});

test("tarjetas: una por peligro, mayor nivel primero, con la primera hora del pico", () => {
  const horas = ["2026-12-08T18:00-05:00", "2026-12-08T19:00-05:00", "2026-12-08T20:00-05:00"];
  const niveles = { helada: [0, 1, 1], incendio: [0, 0, 0], viento: [2, 0, 2], aire_seco: [1, 0, 0] };
  const t = tarjetas(niveles, { desde: 0, hasta: 3 }, horas);
  assert.deepEqual(t.map((x) => [x.peligro, x.nivel, x.hora]),
    [["viento", 2, "18:00"], ["helada", 1, "19:00"], ["aire_seco", 1, "18:00"], ["incendio", 0, "18:00"]]);
});

test("normalizarTelefono y búsqueda sin tildes", () => {
  assert.equal(normalizarTelefono("987 654 321"), "+51987654321");
  assert.equal(normalizarTelefono("+51-987-654-321"), "+51987654321");
  assert.equal(normalizarTelefono("12345"), null);
  assert.equal(normalizarBusqueda("  Cátac "), "catac");
});
