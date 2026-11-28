import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { interpretar } from "../src/bot.ts";
import { recortar } from "../src/telegram.ts";
import {
  BOLETINES,
  PRONOSTICO,
  botonPulsado,
  crearEnv,
  crearPrueba,
  mensajeTexto,
  publicarMuestra,
  webhookInit,
} from "./helpers.mjs";

const enviarUpdate = (p, update, secreto) => p.pedir("/telegram/webhook", webhookInit(update, secreto));

function revisarMensajes(llamadas) {
  for (const l of llamadas) {
    assert.equal(l.payload.parse_mode, undefined, "texto plano: sin parse_mode");
    if (l.metodo === "sendMessage") {
      assert.ok(l.payload.text.length > 0 && l.payload.text.length <= 4096, "texto entre 1 y 4096 caracteres");
    }
  }
}

describe("webhook: secreto X-Telegram-Bot-Api-Secret-Token", () => {
  for (const [caso, secreto] of [
    ["sin cabecera", null],
    ["secreto incorrecto", "otro"],
    ["secreto vacío", ""],
  ]) {
    it(`401 ${caso}, sin llamar a Telegram ni tocar SUBS`, async () => {
      const p = crearPrueba();
      await publicarMuestra(p);
      const r = await enviarUpdate(p, mensajeTexto("/start huaraz"), secreto);
      assert.equal(r.status, 401);
      assert.match((await r.json()).error, /Token secreto del webhook/);
      assert.equal(p.tg.llamadas.length, 0);
      assert.equal(p.env.SUBS.datos.size, 0);
    });
  }

  it("503 si el Worker no tiene TELEGRAM_WEBHOOK_SECRET", async () => {
    const p = crearPrueba({ env: crearEnv({ TELEGRAM_WEBHOOK_SECRET: undefined }) });
    const r = await enviarUpdate(p, mensajeTexto("/start"), "");
    assert.equal(r.status, 503);
    assert.equal(p.tg.llamadas.length, 0);
  });

  it("405 con GET y 400 con JSON roto", async () => {
    const p = crearPrueba();
    assert.equal((await p.pedir("/telegram/webhook")).status, 405);
    const init = webhookInit({});
    init.body = "{roto";
    assert.equal((await p.pedir("/telegram/webhook", init)).status, 400);
    assert.equal(p.tg.llamadas.length, 0);
  });

  it("200 {ok: true} con el secreto correcto; usa el token del bot en la URL", async () => {
    const p = crearPrueba();
    await publicarMuestra(p);
    const r = await enviarUpdate(p, mensajeTexto("/ayuda"));
    assert.equal(r.status, 200);
    assert.deepEqual(await r.json(), { ok: true });
    assert.equal(p.tg.llamadas.length, 1);
    assert.equal(p.tg.llamadas[0].token, "123456:token-bot-de-prueba");
  });
});

describe("interpretar (ruteo de comandos)", () => {
  const casos = [
    ["/start", { tipo: "start", chat_id: 42, lugar: null }],
    ["/start huaraz", { tipo: "start", chat_id: 42, lugar: "huaraz" }],
    ["/start@NinaAlertaBot san_marcos", { tipo: "start", chat_id: 42, lugar: "san_marcos" }],
    ["/start Huaraz", { tipo: "start", chat_id: 42, lugar: "huaraz" }],
    ["/hoy", { tipo: "hoy", chat_id: 42 }],
    ["/HOY@NinaAlertaBot", { tipo: "hoy", chat_id: 42 }],
    ["/lugar", { tipo: "lugar", chat_id: 42 }],
    ["/autoridad", { tipo: "autoridad", chat_id: 42 }],
    ["/autoridades", { tipo: "autoridad", chat_id: 42 }],
    ["/baja", { tipo: "baja", chat_id: 42 }],
    ["/ayuda", { tipo: "ayuda", chat_id: 42 }],
    ["/help", { tipo: "ayuda", chat_id: 42 }],
    ["/otro", { tipo: "desconocido", chat_id: 42 }],
    ["hola", { tipo: "desconocido", chat_id: 42 }],
  ];
  for (const [texto, esperado] of casos) {
    it(`"${texto}" → ${esperado.tipo}`, () => assert.deepEqual(interpretar(mensajeTexto(texto)), esperado));
  }

  it("botón lugar:<id> → elegir", () => {
    const u = botonPulsado("lugar:caraz", 7);
    assert.deepEqual(interpretar(u), { tipo: "elegir", chat_id: 7, lugar: "caraz", callback_id: u.callback_query.id });
  });

  it("en grupos solo responde a comandos; ignora otras actualizaciones", () => {
    assert.deepEqual(interpretar(mensajeTexto("hola", -100, "group")), { tipo: "ignorar" });
    assert.deepEqual(interpretar(mensajeTexto("/hoy", -100, "group")), { tipo: "hoy", chat_id: -100 });
    assert.deepEqual(interpretar({ update_id: 1, edited_message: {} }), { tipo: "ignorar" });
    assert.deepEqual(interpretar(botonPulsado("otra:cosa")), { tipo: "ignorar" });
    assert.deepEqual(interpretar(null), { tipo: "ignorar" });
  });
});

describe("comandos de punta a punta (KV y Bot API falsos)", () => {
  it("/start: bienvenida con teclado de los 17 lugares de la última publicación (+ autoridades)", async () => {
    const p = crearPrueba();
    await publicarMuestra(p);
    await enviarUpdate(p, mensajeTexto("/start"));
    assert.equal(p.tg.llamadas.length, 1);
    const { metodo, payload } = p.tg.llamadas[0];
    assert.equal(metodo, "sendMessage");
    assert.equal(payload.chat_id, 42);
    assert.match(payload.text, /^Hola, soy Nina Alerta\./);
    const botones = payload.reply_markup.inline_keyboard.flat();
    assert.deepEqual(
      botones.map((b) => b.callback_data),
      [...PRONOSTICO.lugares.map((l) => `lugar:${l.id}`), "lugar:autoridades"],
    );
    assert.deepEqual(botones.slice(0, -1).map((b) => b.text), PRONOSTICO.lugares.map((l) => l.nombre));
    for (const b of botones) assert.ok(new TextEncoder().encode(b.callback_data).length <= 64);
    assert.ok(payload.reply_markup.inline_keyboard.every((fila) => fila.length <= 2));
    assert.equal(p.env.SUBS.datos.size, 0, "/start sin lugar no suscribe");
    revisarMensajes(p.tg.llamadas);
  });

  it("/start sin pronóstico publicado: lo dice y no muestra teclado", async () => {
    const p = crearPrueba();
    await enviarUpdate(p, mensajeTexto("/start huaraz"));
    assert.equal(p.tg.llamadas.length, 1);
    assert.match(p.tg.llamadas[0].payload.text, /Todavía no hay un pronóstico publicado/);
    assert.equal(p.tg.llamadas[0].payload.reply_markup, undefined);
    assert.equal(p.env.SUBS.datos.size, 0);
  });

  it("deep link /start huaraz (botón de la web, ?start=huaraz): suscribe directo y manda el boletín", async () => {
    const p = crearPrueba();
    await publicarMuestra(p);
    await enviarUpdate(p, mensajeTexto("/start huaraz"));
    const sub = p.env.SUBS.datos.get("chat:42");
    assert.deepEqual(JSON.parse(sub.valor), {
      chat_id: 42,
      lugar: "huaraz",
      desde: "2026-11-28T23:15:04.000Z",
      actualizado: "2026-11-28T23:15:04.000Z",
    });
    assert.deepEqual(sub.metadata, { lugar: "huaraz" });
    assert.deepEqual(p.tg.llamadas.map((l) => l.metodo), ["sendMessage", "sendMessage"]);
    assert.match(p.tg.llamadas[0].payload.text, /^Listo: cada día a las 06:00 \(hora de Perú\) te enviaré el boletín de Huaraz\./);
    assert.equal(p.tg.llamadas[1].payload.text, BOLETINES.textos.huaraz);
    revisarMensajes(p.tg.llamadas);
  });

  it("deep link /start autoridades suscribe al boletín de autoridades", async () => {
    const p = crearPrueba();
    await publicarMuestra(p);
    await enviarUpdate(p, mensajeTexto("/start autoridades"));
    assert.equal(p.env.SUBS.json("chat:42").lugar, "autoridades");
    assert.equal(p.tg.llamadas[1].payload.text, BOLETINES.textos.autoridades);
  });

  it("deep link con lugar desconocido: no suscribe y muestra el teclado", async () => {
    const p = crearPrueba();
    await publicarMuestra(p);
    await enviarUpdate(p, mensajeTexto("/start lima"));
    assert.equal(p.env.SUBS.datos.size, 0);
    assert.equal(p.tg.llamadas.length, 1);
    assert.equal(p.tg.llamadas[0].payload.text, "No encontré el lugar «lima». Elige uno de la lista:");
    assert.ok(p.tg.llamadas[0].payload.reply_markup.inline_keyboard.length > 0);
  });

  it("botón de lugar: responde el callback, cambia el lugar y conserva `desde`", async () => {
    const p = crearPrueba();
    await publicarMuestra(p);
    await enviarUpdate(p, mensajeTexto("/start huaraz"));
    p.tg.llamadas.length = 0;
    const u = botonPulsado("lugar:caraz");
    await enviarUpdate(p, u);
    assert.deepEqual(p.tg.llamadas.map((l) => l.metodo), ["answerCallbackQuery", "sendMessage", "sendMessage"]);
    assert.deepEqual(p.tg.llamadas[0].payload, { callback_query_id: u.callback_query.id, text: "Listo: Caraz" });
    assert.equal(p.tg.llamadas[2].payload.text, BOLETINES.textos.caraz);
    const sub = p.env.SUBS.json("chat:42");
    assert.equal(sub.lugar, "caraz");
    assert.equal(sub.desde, "2026-11-28T23:15:04.000Z");
    assert.deepEqual(p.env.SUBS.datos.get("chat:42").metadata, { lugar: "caraz" });
  });

  it("botón con un lugar que ya no existe: no suscribe", async () => {
    const p = crearPrueba();
    await publicarMuestra(p);
    await enviarUpdate(p, botonPulsado("lugar:viejo"));
    assert.equal(p.env.SUBS.datos.size, 0);
    assert.equal(p.tg.llamadas[0].payload.text, "Ese lugar ya no está disponible");
  });

  it("/hoy: boletín del lugar suscrito; sin suscripción, el teclado", async () => {
    const p = crearPrueba();
    await publicarMuestra(p);
    await enviarUpdate(p, mensajeTexto("/hoy"));
    assert.match(p.tg.llamadas[0].payload.text, /^Aún no elegiste tu lugar/);
    assert.ok(p.tg.llamadas[0].payload.reply_markup);
    await enviarUpdate(p, mensajeTexto("/start yungay"));
    p.tg.llamadas.length = 0;
    await enviarUpdate(p, mensajeTexto("/hoy"));
    assert.equal(p.tg.llamadas.length, 1);
    assert.equal(p.tg.llamadas[0].payload.text, BOLETINES.textos.yungay);
  });

  it("/hoy con pronóstico de más de 30 h: avisa que puede estar desactualizado", async () => {
    const env = crearEnv();
    const p0 = crearPrueba({ env });
    await publicarMuestra(p0);
    await enviarUpdate(p0, mensajeTexto("/start huaraz"));
    const p = crearPrueba({ env, ahora: Date.parse("2026-11-30T12:00:00Z") });
    await enviarUpdate(p, mensajeTexto("/hoy"));
    assert.match(p.tg.llamadas[0].payload.text, /^Aviso: no hay un pronóstico nuevo desde 2026-11-28T14:00/);
    assert.ok(p.tg.llamadas[0].payload.text.endsWith(BOLETINES.textos.huaraz));
  });

  it("/lugar muestra el lugar actual y el teclado", async () => {
    const p = crearPrueba();
    await publicarMuestra(p);
    await enviarUpdate(p, mensajeTexto("/start chavin"));
    p.tg.llamadas.length = 0;
    await enviarUpdate(p, mensajeTexto("/lugar"));
    assert.equal(p.tg.llamadas[0].payload.text, "Tu lugar ahora es Chavín de Huántar. Elige otro si quieres cambiarlo:");
    assert.ok(p.tg.llamadas[0].payload.reply_markup.inline_keyboard.length >= 9);
  });

  it("/autoridad manda el boletín de autoridades", async () => {
    const p = crearPrueba();
    await publicarMuestra(p);
    await enviarUpdate(p, mensajeTexto("/autoridad"));
    assert.equal(p.tg.llamadas[0].payload.text, BOLETINES.textos.autoridades);
  });

  it("/baja borra la suscripción; sin suscripción lo dice", async () => {
    const p = crearPrueba();
    await publicarMuestra(p);
    await enviarUpdate(p, mensajeTexto("/start huaraz"));
    p.tg.llamadas.length = 0;
    await enviarUpdate(p, mensajeTexto("/baja"));
    assert.equal(p.env.SUBS.datos.has("chat:42"), false);
    assert.match(p.tg.llamadas[0].payload.text, /^Listo, ya no recibirás el boletín diario/);
    await enviarUpdate(p, mensajeTexto("/baja"));
    assert.match(p.tg.llamadas[1].payload.text, /^No tenías una suscripción activa/);
  });

  it("/ayuda y texto libre responden con los comandos; todo en texto plano y < 4096", async () => {
    const p = crearPrueba();
    await publicarMuestra(p);
    await enviarUpdate(p, mensajeTexto("/ayuda"));
    await enviarUpdate(p, mensajeTexto("hola"));
    assert.match(p.tg.llamadas[0].payload.text, /\/hoy/);
    assert.match(p.tg.llamadas[1].payload.text, /^No entendí ese mensaje/);
    revisarMensajes(p.tg.llamadas);
  });
});

describe("recortar", () => {
  it("deja los textos cortos y recorta los largos a 4096 como máximo", () => {
    assert.equal(recortar("hola"), "hola");
    const largo = "a".repeat(5000);
    const r = recortar(largo);
    assert.equal(r.length <= 4096, true);
    assert.match(r, /mensaje recortado/);
    assert.equal(recortar("x".repeat(4096)).length, 4096);
  });
});
