import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { maxEnvios, pronosticoFresco, seleccionarEnvios } from "../src/cron.ts";
import { PIE_DIARIO } from "../src/textos.ts";
import { BOLETINES, PRONOSTICO, crearCtx, crearEnv, crearPrueba, mensajeTexto, publicarMuestra, webhookInit } from "./helpers.mjs";

const H = 3600_000;
const GEN = Date.parse(PRONOSTICO.generado_utc);
const ONCE_UTC = Date.parse("2026-11-29T11:00:00Z");

describe("selección del cron", () => {
  const meta = { generado_utc: PRONOSTICO.generado_utc };

  it("fresco solo si el pronóstico tiene menos de 30 h", () => {
    assert.equal(pronosticoFresco(meta, GEN + 29.99 * H), true);
    assert.equal(pronosticoFresco(meta, GEN + 30 * H), false);
    assert.equal(pronosticoFresco(meta, GEN + 48 * H), false);
    assert.equal(pronosticoFresco({ generado_utc: "no es fecha" }, GEN), false);
  });

  it("cada suscriptor recibe el boletín de su lugar (+ pie); sin lugar o sin boletín se omite", () => {
    const { envios, omitidos } = seleccionarEnvios(
      [
        { chat_id: 1, lugar: "huaraz" },
        { chat_id: 2, lugar: "autoridades" },
        { chat_id: 3, lugar: "lima" },
        { chat_id: 4, lugar: null },
      ],
      BOLETINES.textos,
    );
    assert.deepEqual(envios, [
      { chat_id: 1, lugar: "huaraz", texto: BOLETINES.textos.huaraz + PIE_DIARIO },
      { chat_id: 2, lugar: "autoridades", texto: BOLETINES.textos.autoridades + PIE_DIARIO },
    ]);
    assert.deepEqual(omitidos, [
      { chat_id: 3, lugar: "lima", motivo: "sin_boletin" },
      { chat_id: 4, lugar: null, motivo: "sin_lugar" },
    ]);
  });

  it("MAX_ENVIOS_POR_CORRIDA: entero 1..1000, si no 40", () => {
    assert.equal(maxEnvios("40"), 40);
    assert.equal(maxEnvios("2"), 2);
    assert.equal(maxEnvios("5000"), 1000);
    assert.equal(maxEnvios("0"), 40);
    assert.equal(maxEnvios("x"), 40);
    assert.equal(maxEnvios(undefined), 40);
  });
});

/** Publica la muestra y suscribe los chats dados por el webhook (como lo haría un usuario real). */
async function preparar(subs, { env = crearEnv(), responder } = {}) {
  const alta = crearPrueba({ env });
  await publicarMuestra(alta);
  for (const [chat, lugar] of subs) await alta.pedir("/telegram/webhook", webhookInit(mensajeTexto(`/start ${lugar}`, chat)));
  return crearPrueba({ env, responder });
}

async function correrCron(p, scheduledTime = ONCE_UTC) {
  const ctx = crearCtx();
  await p.worker.scheduled({ scheduledTime, cron: "0 11 * * *", noRetry() {} }, p.env, ctx);
  assert.equal(ctx.promesas.length, 1, "el trabajo va en ctx.waitUntil");
  await ctx.terminar();
}

describe("cron diario 11:00 UTC", () => {
  it("envía a cada suscriptor su boletín, en secuencia con pausas, y marca el día como completo", async () => {
    const p = await preparar([
      [101, "huaraz"],
      [102, "caraz"],
      [103, "autoridades"],
    ]);
    await correrCron(p);
    const envios = p.tg.llamadas.filter((l) => l.metodo === "sendMessage");
    assert.deepEqual(
      envios.map((l) => [l.payload.chat_id, l.payload.text]),
      [
        [101, BOLETINES.textos.huaraz + PIE_DIARIO],
        [102, BOLETINES.textos.caraz + PIE_DIARIO],
        [103, BOLETINES.textos.autoridades + PIE_DIARIO],
      ],
    );
    for (const l of envios) assert.equal(l.payload.parse_mode, undefined);
    assert.deepEqual(p.pausas, [50, 50]);
    const prog = p.env.FORECAST.json("envio:2026-11-29");
    assert.deepEqual(prog, { generado: "2026-11-28T23:15:04Z", cursor: null, completo: true, enviados: 3, fallidos: 0, bajas: 0, omitidos: 0 });
    assert.equal(p.env.FORECAST.datos.get("envio:2026-11-29").expirationTtl, 3 * 24 * 3600);
  });

  it("una segunda corrida el mismo día no reenvía nada", async () => {
    const p = await preparar([[101, "huaraz"]]);
    await correrCron(p);
    const n = p.tg.llamadas.length;
    await correrCron(p, ONCE_UTC + 60_000);
    assert.equal(p.tg.llamadas.length, n);
  });

  it("no envía si el pronóstico tiene 30 h o más", async () => {
    const p = await preparar([[101, "huaraz"]]);
    await correrCron(p, GEN + 30 * H);
    assert.equal(p.tg.llamadas.length, 0);
    assert.equal(p.env.FORECAST.datos.has("envio:2026-11-30"), false);
  });

  it("no envía si no hay nada publicado", async () => {
    const p = crearPrueba();
    await correrCron(p);
    assert.equal(p.tg.llamadas.length, 0);
  });

  it("403 (bloqueó el bot) borra la suscripción; otros errores se cuentan y el resto sigue", async () => {
    const responder = (l) => {
      if (l.payload.chat_id === 101) return { status: 403, body: { ok: false, error_code: 403, description: "Forbidden: bot was blocked by the user" } };
      if (l.payload.chat_id === 102) return { status: 400, body: { ok: false, error_code: 400, description: "Bad Request: chat not found" } };
      return { status: 200, body: { ok: true, result: {} } };
    };
    const p = await preparar(
      [
        [101, "huaraz"],
        [102, "caraz"],
        [103, "yungay"],
      ],
      { responder },
    );
    await correrCron(p);
    assert.equal(p.env.SUBS.datos.has("chat:101"), false, "403 → baja");
    assert.equal(p.env.SUBS.datos.has("chat:102"), true, "400 → se conserva");
    assert.equal(p.env.SUBS.datos.has("chat:103"), true);
    const prog = p.env.FORECAST.json("envio:2026-11-29");
    assert.deepEqual([prog.enviados, prog.fallidos, prog.bajas, prog.completo], [1, 1, 1, true]);
  });

  it("429: espera retry_after y reintenta una vez", async () => {
    let primera = true;
    const responder = () => {
      if (primera) {
        primera = false;
        return { status: 429, body: { ok: false, error_code: 429, description: "Too Many Requests", parameters: { retry_after: 3 } } };
      }
      return { status: 200, body: { ok: true, result: {} } };
    };
    const p = await preparar([[101, "huaraz"]], { responder });
    await correrCron(p);
    assert.equal(p.tg.llamadas.length, 2);
    assert.deepEqual(p.pausas, [3000]);
    assert.equal(p.env.FORECAST.json("envio:2026-11-29").enviados, 1);
  });

  it("con más suscriptores que MAX_ENVIOS_POR_CORRIDA, la corrida siguiente del día sigue desde el cursor", async () => {
    const env = crearEnv({ MAX_ENVIOS_POR_CORRIDA: "2" });
    const p = await preparar(
      [
        [101, "huaraz"],
        [102, "caraz"],
        [103, "yungay"],
      ],
      { env },
    );
    await correrCron(p);
    assert.deepEqual(p.tg.llamadas.map((l) => l.payload.chat_id), [101, 102]);
    const parcial = p.env.FORECAST.json("envio:2026-11-29");
    assert.equal(parcial.completo, false);
    assert.notEqual(parcial.cursor, null);
    await correrCron(p, ONCE_UTC + 15 * 60_000);
    assert.deepEqual(p.tg.llamadas.map((l) => l.payload.chat_id), [101, 102, 103]);
    const fin = p.env.FORECAST.json("envio:2026-11-29");
    assert.deepEqual([fin.completo, fin.enviados], [true, 3]);
  });

  it("sin TELEGRAM_BOT_TOKEN no llama a nada", async () => {
    const p = await preparar([[101, "huaraz"]]);
    assert.equal(p.env.SUBS.datos.size, 1);
    p.env.TELEGRAM_BOT_TOKEN = undefined;
    await correrCron(p);
    assert.equal(p.tg.llamadas.length, 0);
    assert.equal(p.env.FORECAST.datos.has("envio:2026-11-29"), false);
  });
});
