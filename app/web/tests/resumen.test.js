// Textos del productor y ranking de la autoridad, con lugares sintéticos y con la muestra real.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  peorAviso, titular, filasQuema, resumenFranja, marcasDias, ranking, temp,
} from "../js/resumen.js";
import { fechaPeru, diaRelativo, etiquetaHora, emitidoLocal } from "../js/tiempo.js";

const muestra = JSON.parse(readFileSync(new URL("./fixtures/pronostico-2026-11-28.json", import.meta.url), "utf8"));
const HORAS = muestra.horas_local; // 2026-11-28T14:00-05:00 … 72 h
const HOY = "2026-11-28";

function peor(nivel, hora = "05:00", valor = 0, campo = "T_C") {
  return { nivel, hora_local: hora, valor, campo, hora_valor: hora };
}
function lugarSintetico(dias, horario = {}) {
  const cero = Array(72).fill(0);
  return {
    id: "x", nombre: "Marcará", elevacion_m: 2750,
    horario: {
      T_C: horario.T_C || Array(72).fill(10), HR: horario.HR || Array(72).fill(60),
      viento_ms: horario.viento_ms || Array(72).fill(2), viento_dir_deg: cero,
      niveles: { helada: horario.helada || cero, incendio: horario.incendio || cero, viento: cero, aire_seco: cero },
    },
    dias,
  };
}
const sinNada = { helada: peor(0, "19:00", 8), incendio: peor(0, "14:00", 60, "HR"), viento: peor(0, "14:00", 3, "VIENTO"), aire_seco: peor(0, "14:00", 60, "HR") };

test("tiempo: fecha de Perú, día relativo y etiquetas", () => {
  assert.equal(fechaPeru(Date.UTC(2026, 10, 29, 3, 0)), "2026-11-28"); // 22:00 en Perú
  assert.equal(diaRelativo("2026-11-28", HOY), "hoy");
  assert.equal(diaRelativo("2026-11-29", HOY), "mañana");
  assert.equal(diaRelativo("2026-11-30", HOY), "el lunes 30");
  assert.equal(etiquetaHora("2026-11-28T14:00-05:00"), "Sáb 28 · 14:00");
  assert.equal(emitidoLocal("2026-11-28T19:09:42Z"), "sáb 28 nov, 14:09");
});

test("temp() usa el signo menos tipográfico", () => {
  assert.equal(temp(-4.2), "−4 °C");
  assert.equal(temp(0.4), "0 °C");
  assert.equal(temp(8.6), "9 °C");
});

test("peor aviso: gana el nivel más alto y, a igual nivel, el más temprano", () => {
  const dias = [
    { fecha: "2026-11-28", horas: 10, peor: { ...sinNada, incendio: peor(2, "14:00", 24, "HR") }, ventana_quema: [], horas_quema: 0, horas_de_dia: 3 },
    { fecha: "2026-11-29", horas: 24, peor: { ...sinNada, helada: peor(3, "04:00", -4.2) }, ventana_quema: [], horas_quema: 0, horas_de_dia: 10 },
  ];
  const a = peorAviso(lugarSintetico(dias));
  assert.equal(a.peligro, "helada");
  assert.equal(a.nivel, 3);
  assert.equal(a.dia.fecha, "2026-11-29");
  const t = titular(a, lugarSintetico(dias), HOY, HORAS);
  assert.equal(t.titulo, "Helada fuerte mañana: −4 °C a las 04:00");
  assert.equal(t.valor, "−4 °C");
  assert.equal(t.nivel, 3);
  assert.equal(t.acciones[0], "Helada fuerte: protege cultivos y animales, abriga a la familia.");
  assert.equal(t.acciones[1], "No quemes rastrojo; ten agua a mano.");
});

test("titulares de incendio, viento y aire seco (HR redondeada hacia abajo, viento en km/h)", () => {
  const mk = (p, v) => [{ fecha: "2026-11-30", horas: 24, peor: { ...sinNada, [p]: v }, ventana_quema: [], horas_quema: 0, horas_de_dia: 10 }];
  const inc = mk("incendio", peor(2, "13:00", 29.8, "HR"));
  assert.equal(titular(peorAviso(lugarSintetico(inc)), lugarSintetico(inc), HOY, HORAS).titulo, "Peligro alto de incendio el lunes 30: humedad de 29 % a las 13:00");
  const vi = mk("viento", peor(1, "14:00", 8.3, "VIENTO"));
  const tv = titular(peorAviso(lugarSintetico(vi)), lugarSintetico(vi), HOY, HORAS);
  assert.equal(tv.titulo, "Viento fuerte el lunes 30: hasta 30 km/h a las 14:00");
  assert.equal(tv.valor, "30 km/h");
  const se = mk("aire_seco", peor(3, "12:00", 19.9, "HR"));
  assert.equal(titular(peorAviso(lugarSintetico(se)), lugarSintetico(se), HOY, HORAS).titulo, "Aire muy seco el lunes 30: humedad de 19 % a las 12:00");
});

test("sin avisos: titular tranquilo con la mínima de las 72 h", () => {
  const T = Array(72).fill(9); T[15] = 3.6; // 2026-11-29T05:00
  const l = lugarSintetico([{ fecha: HOY, horas: 10, peor: sinNada, ventana_quema: [], horas_quema: 0, horas_de_dia: 3 }], { T_C: T });
  const a = peorAviso(l);
  assert.equal(a.nivel, 0);
  const t = titular(a, l, HOY, HORAS);
  assert.equal(t.titulo, "Sin avisos en las próximas 72 horas");
  assert.equal(t.sub, "La mínima será de 4 °C mañana a las 05:00, en la celda de 3 km de Marcará (2 750 m).");
  assert.equal(t.valor, "4 °C");
  assert.deepEqual(t.acciones, ["Nada especial: buen día para la chacra."]);
});

test("ventana de quema: sí con horario, no con la razón del día", () => {
  const HR = Array(72).fill(60); const V = Array(72).fill(2);
  // 2026-11-29 de día = índices 17..26 (07:00..16:00): viento 7 m/s a las 13:00 (índice 23)
  V[23] = 7; HR[23] = 35;
  const l = lugarSintetico([
    { fecha: HOY, horas: 10, peor: sinNada, ventana_quema: [["15:00", "17:00"]], horas_quema: 2, horas_de_dia: 3 },
    { fecha: "2026-11-29", horas: 24, peor: sinNada, ventana_quema: [], horas_quema: 0, horas_de_dia: 10 },
    { fecha: "2026-11-30", horas: 24, peor: { ...sinNada, incendio: peor(2, "13:00", 24.6, "HR") }, ventana_quema: [], horas_quema: 0, horas_de_dia: 10 },
    { fecha: "2026-12-01", horas: 14, peor: sinNada, ventana_quema: [["07:00", "09:00"], ["10:00", "12:00"]], horas_quema: 4, horas_de_dia: 7 },
  ], { HR, viento_ms: V });
  const f = filasQuema(l, HOY, HORAS);
  assert.equal(f.length, 3);
  assert.deepEqual(f.map((x) => x.ok), [true, false, false]);
  assert.equal(f[0].titulo, "Hoy, mejor de 15:00 a 17:00");
  assert.equal(f[0].detalle, "Viento suave y aire húmedo. Ten agua a la mano y avisa a tus vecinos.");
  assert.equal(f[1].titulo, "Mañana, no quemes");
  assert.equal(f[1].detalle, "De día el viento llega a 25 km/h y la humedad baja a 35 %: el fuego se escapa fácil.");
  assert.equal(f[2].titulo, "El lunes 30, no quemes");
  assert.equal(f[2].detalle, "Peligro alto de incendio: la humedad baja a 24 % a las 13:00.");
});

test("resumen de franja en texto (equivalente accesible) y marcas de días", () => {
  const n = Array(72).fill(0); n[22] = 1; n[23] = 1; n[24] = 2;
  assert.equal(resumenFranja(Array(72).fill(0), HORAS, "Helada"), "Helada: sin aviso en las 72 horas.");
  assert.equal(resumenFranja(n, HORAS, "Viento"), "Viento: moderado dom 29 de 12:00 a 14:00; alto dom 29 de 14:00 a 15:00.");
  const m = marcasDias(HORAS);
  assert.deepEqual(m.map((x) => [x.indice, x.etiqueta]), [[0, "Sáb 28"], [10, "Dom 29"], [34, "Lun 30"], [58, "Mar 1"]]);
  assert.deepEqual(m.map((x) => x.largo), [10, 24, 24, 14]);
});

test("ranking real: 17 lugares ordenados por pico, luego hora del pico", () => {
  const r = ranking(muestra, "viento", 0);
  assert.equal(r.length, 17);
  for (let i = 1; i < r.length; i++) {
    const a = r[i - 1], b = r[i];
    assert.ok(a.pico > b.pico || (a.pico === b.pico && (a.pico === 0 || a.horaPico <= b.horaPico)), `${a.lugar.id} antes que ${b.lugar.id}`);
  }
  const top = r[0];
  assert.equal(top.pico, Math.max(...top.lugar.horario.niveles.viento));
  assert.equal(top.ahora, top.lugar.horario.niveles.viento[0]);
  // la muestra del 28/11 tiene viento moderado en Yungay, Llanganuco y Huaraz (boletín de autoridades)
  assert.deepEqual(r.filter((x) => x.pico >= 1).map((x) => x.lugar.id).sort(), ["huaraz", "llanganuco", "yungay"]);
});
