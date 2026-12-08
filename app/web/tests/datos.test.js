// Pruebas del decodificador de grillas (zlib + base64) contra la muestra real del 28/11/2026 (tests/fixtures).
// Correr desde la raíz del repo: node --test app/web/tests/
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { deflateSync } from "node:zlib";
import {
  decodificarArreglo, puedeDescomprimir, valorCelda, validarPronostico, cargarJson, SinDescompresion,
} from "../js/datos.js";

const muestra = JSON.parse(readFileSync(new URL("./fixtures/pronostico-2026-11-28.json", import.meta.url), "utf8"));

function codificar(typed, dtype, forma, extra = {}) {
  const bytes = Buffer.from(typed.buffer, typed.byteOffset, typed.byteLength);
  return { codificacion: "zlib+base64", dtype, forma, datos: deflateSync(bytes).toString("base64"), ...extra };
}

test("decodifica uint8 y int16 (little-endian, negativos) con su forma", async () => {
  const u = await decodificarArreglo(codificar(Uint8Array.from([0, 1, 2, 3, 255, 7]), "uint8", [2, 3]));
  assert.ok(u.datos instanceof Uint8Array);
  assert.deepEqual([...u.datos], [0, 1, 2, 3, 255, 7]);
  assert.deepEqual(u.forma, [2, 3]);
  const i = await decodificarArreglo(codificar(Int16Array.from([-300, 0, 6768, -1]), "int16", [4], { escala: 0.1 }));
  assert.ok(i.datos instanceof Int16Array);
  assert.deepEqual([...i.datos], [-300, 0, 6768, -1]);
  assert.equal(i.escala, 0.1);
});

test("rechaza codificación, dtype o largo que no calzan", async () => {
  const bueno = codificar(Uint8Array.from([1, 2, 3]), "uint8", [3]);
  await assert.rejects(decodificarArreglo({ ...bueno, codificacion: "gzip" }), /codificaci/);
  await assert.rejects(decodificarArreglo({ ...bueno, dtype: "float32" }), /dtype/);
  await assert.rejects(decodificarArreglo({ ...bueno, forma: [4] }), /forma/);
});

test("sin DecompressionStream falla con SinDescompresion (la vista lo muestra)", async () => {
  const original = globalThis.DecompressionStream;
  try {
    globalThis.DecompressionStream = undefined;
    assert.equal(puedeDescomprimir(), false);
    await assert.rejects(decodificarArreglo(codificar(Uint8Array.from([1]), "uint8", [1])), SinDescompresion);
  } finally {
    globalThis.DecompressionStream = original;
  }
  assert.equal(puedeDescomprimir(), true);
});

test("la grilla de cada peligro coincide con el horario de los 17 lugares (filas sur→norte)", async () => {
  const { filas, columnas } = muestra.grilla;
  assert.equal(filas, 70);
  assert.equal(columnas, 35);
  assert.equal(muestra.lugares.length, 17);
  for (const [id, p] of Object.entries(muestra.peligros)) {
    const g = await decodificarArreglo(p.niveles_grilla);
    assert.deepEqual(g.forma, [72, 70, 35], id);
    let maxima = 0;
    for (const lugar of muestra.lugares) {
      for (let h = 0; h < 72; h++) {
        assert.equal(valorCelda(g, h, lugar.fila, lugar.columna), lugar.horario.niveles[id][h], `${id} ${lugar.id} h${h}`);
      }
    }
    for (let h = 0; h < 72; h++) {
      let m = 0;
      for (let k = 0; k < filas * columnas; k++) m = Math.max(m, g.datos[h * filas * columnas + k]);
      assert.equal(m, p.max_nivel_por_hora[h], `${id} max h${h}`);
      maxima = Math.max(maxima, m);
    }
    assert.ok(maxima <= 3);
  }
  const elev = await decodificarArreglo(muestra.grilla.elevacion_m);
  for (const lugar of muestra.lugares) assert.equal(valorCelda(elev, null, lugar.fila, lugar.columna), lugar.elevacion_m, lugar.id);
});

test("validarPronostico acepta pronostico-3km v1 y rechaza otros", () => {
  assert.equal(validarPronostico(muestra), true);
  assert.equal(validarPronostico({ ...muestra, version: 2 }), false);
  assert.equal(validarPronostico({ esquema: "otro" }), false);
  assert.equal(validarPronostico(null), false);
});

test("cargarJson usa la API y cae al respaldo si falla o no valida", async () => {
  const llamadas = [];
  const respuestas = {
    "/api/x": { ok: false, status: 404 },
    "/data/x.json": { ok: true, status: 200, json: async () => ({ bien: true }) },
  };
  const fetchFalso = async (url) => { llamadas.push(url); const r = respuestas[url]; if (!r) throw new Error("red"); return r; };
  const r = await cargarJson(["/api/x", "/data/x.json"], (d) => d.bien === true, fetchFalso);
  assert.deepEqual(llamadas, ["/api/x", "/data/x.json"]);
  assert.equal(r.origen, "respaldo");
  assert.deepEqual(r.datos, { bien: true });

  const r2 = await cargarJson(["/data/x.json"], () => true, fetchFalso);
  assert.equal(r2.origen, "api");
  await assert.rejects(cargarJson(["/nada"], () => true, fetchFalso), /No se pudo cargar/);
  await assert.rejects(cargarJson(["/data/x.json"], () => false, fetchFalso), /No se pudo cargar/);
});
