// Colores de nivel: mismos que el diseño (docs/design-spec) y contraste AA del texto sobre cada relleno.
import { test } from "node:test";
import assert from "node:assert/strict";
import { NIVELES, nivel, PELIGROS, PELIGRO_META, PAPEL, CREMA, contraste } from "../js/niveles.js";

test("cuatro niveles 0–3 con los colores del diseño", () => {
  assert.deepEqual(NIVELES.map((n) => n.relleno), ["#f1e8cf", "#e2b04a", "#c8642a", "#a5361f"]);
  assert.deepEqual(NIVELES.map((n) => n.nombre), ["Sin aviso", "Moderado", "Alto", "Extremo"]);
  assert.deepEqual(NIVELES.map((n) => n.accion), ["sin aviso", "estar atento", "prepararse", "actuar ya"]);
});

test("nivel() acota valores fuera de rango y no numéricos", () => {
  assert.equal(nivel(-1).n, 0);
  assert.equal(nivel(7).n, 3);
  assert.equal(nivel(undefined).n, 0);
  assert.equal(nivel(2).nombre, "Alto");
});

test("contraste() reproduce valores conocidos de WCAG", () => {
  assert.equal(contraste("#000000", "#ffffff").toFixed(1), "21.0");
  assert.equal(contraste("#ffffff", "#ffffff").toFixed(1), "1.0");
});

test("tinta sobre relleno y texto de nivel sobre papel cumplen AA (4.5:1)", () => {
  for (const n of NIVELES) {
    assert.ok(contraste(n.tinta, n.relleno) >= 4.5, `tinta ${n.n}: ${contraste(n.tinta, n.relleno)}`);
    assert.ok(contraste(n.texto, PAPEL) >= 4.5, `texto ${n.n} sobre papel`);
    assert.ok(contraste(n.texto, CREMA) >= 4.5, `texto ${n.n} sobre crema`);
  }
});

test("los cuatro peligros del esquema tienen nombre, acciones por nivel e ícono", () => {
  assert.deepEqual(PELIGROS, ["helada", "incendio", "viento", "aire_seco"]);
  for (const id of PELIGROS) {
    const m = PELIGRO_META[id];
    assert.ok(m.nombre && m.detalle && m.icono, id);
    assert.equal(m.acciones.length, 4, id);
    assert.equal(m.autoridad.length, 4, id);
  }
});
