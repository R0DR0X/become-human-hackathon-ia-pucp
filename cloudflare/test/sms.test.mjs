import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { celdaMasCercana, cuando, decodificarGrillas, mensajeDelDia, peorAviso } from "../src/alertas.ts";
import { maxEnvios, pronosticoFresco } from "../src/cron.ts";
import { crearEnviador, normalizarTelefono, textoSms } from "../src/sms.ts";
import { PRONOSTICO, crearCtx, crearEnv, crearPrueba, publicarMuestra } from "./helpers.mjs";

const H = 3600_000;
const GEN = Date.parse(PRONOSTICO.generado_utc);
const ONCE_UTC = Date.parse("2026-11-29T11:00:00Z");
const BAJA = "nina-alerta.rodrigopianto2005.workers.dev/baja";
const GSM_BASICO = /^[\x20-\x7e\n]*$/;

const postJson = (cuerpo, ip = "203.0.113.7") => ({
  method: "POST",
  headers: { "Content-Type": "application/json", "CF-Connecting-IP": ip },
  body: JSON.stringify(cuerpo),
});

async function conPronostico(opciones) {
  const p = crearPrueba(opciones);
  await publicarMuestra(p);
  return p;
}

const smslog = (env) => [...env.SUBS.datos.keys()].filter((k) => k.startsWith("smslog:")).map((k) => env.SUBS.json(k));

describe("normalizarTelefono", () => {
  for (const [entrada, esperado] of [
    ["987654321", "+51987654321"],
    ["987 654 321", "+51987654321"],
    ["+51 987-654-321", "+51987654321"],
    ["51987654321", "+51987654321"],
    ["0051 (987) 654.321", "+51987654321"],
    ["887654321", null],
    ["98765432", null],
    ["9876543210", null],
    ["+1 987654321", null],
    ["hola", null],
    [987654321, null],
    [undefined, null],
  ]) {
    it(`${JSON.stringify(entrada)} → ${esperado}`, () => assert.equal(normalizarTelefono(entrada), esperado));
  }
});

describe("texto del SMS", () => {
  it("quita tildes y símbolos fuera de GSM-7 y corta a 300", () => {
    assert.equal(textoSms("Cátac · niño «frío» a −3 °C"), 'Catac - nino "frio" a 3 C');
    const largo = textoSms("a".repeat(400));
    assert.equal(largo.length, 300);
    assert.ok(largo.endsWith("..."));
  });

  it("cuando(): día corto y hora local", () => assert.equal(cuando("2026-11-29T04:00-05:00"), "dom 29, 04:00"));

  it("cada lugar con peligro recibe un SMS ≤ 300 caracteres, GSM-7, con nivel, acción y BAJA", () => {
    let conAviso = 0;
    for (const l of PRONOSTICO.lugares) {
      const m = mensajeDelDia(PRONOSTICO, { tipo: "lugar", id: l.id }, {}, ONCE_UTC, BAJA);
      if (m.texto === null) continue;
      conAviso += 1;
      assert.ok(m.texto.length <= 300, `${l.id}: ${m.texto.length}`);
      assert.match(m.texto, GSM_BASICO);
      assert.match(m.texto, /^Nina Alerta: .+ \(nivel [123] de 3\) en .+ desde \w{3} \d{1,2}, \d{2}:\d{2}\. .+\. BAJA en /);
      assert.ok(m.texto.endsWith(`BAJA en ${BAJA}`));
    }
    assert.ok(conAviso > 0, "la muestra tiene al menos un lugar con peligro");
  });

  it("sin peligro en las próximas 24 h no hay mensaje", () => {
    const p = structuredClone(PRONOSTICO);
    const l = p.lugares[0];
    for (const k of Object.keys(l.horario.niveles)) l.horario.niveles[k] = l.horario.niveles[k].map(() => 0);
    assert.deepEqual(mensajeDelDia(p, { tipo: "lugar", id: l.id }, {}, ONCE_UTC, BAJA), { texto: null, motivo: "sin_peligro" });
    assert.equal(mensajeDelDia(p, { tipo: "lugar", id: "lima" }, {}, ONCE_UTC, BAJA).motivo, "objetivo_desconocido");
  });

  it("peorAviso: el nivel más alto gana; empate → orden helada, incendio, viento, aire_seco", () => {
    const n = { helada: [0, 2, 2], incendio: [0, 0, 2], viento: [1, 0, 0], aire_seco: [0, 0, 3] };
    assert.deepEqual(peorAviso(n, 0, 2), { peligro: "helada", nivel: 2, indice: 1 });
    assert.deepEqual(peorAviso(n, 0, 3), { peligro: "aire_seco", nivel: 3, indice: 2 });
    assert.equal(peorAviso({ helada: [0, 0] }, 0, 2), null);
  });
});

describe("grilla", () => {
  it("celdaMasCercana: Huaraz cae en su fila/columna; fuera del bbox → null", () => {
    const hz = PRONOSTICO.lugares.find((l) => l.id === "huaraz");
    assert.deepEqual(celdaMasCercana(PRONOSTICO.grilla, hz.lat_pixel, hz.lon_pixel), { fila: hz.fila, columna: hz.columna });
    assert.equal(celdaMasCercana(PRONOSTICO.grilla, -12.05, -77.04), null, "Lima");
    assert.equal(celdaMasCercana(PRONOSTICO.grilla, -9.5, -78.6), null, "costa");
  });

  it("la celda de un lugar da los mismos niveles que el lugar", async () => {
    const grillas = await decodificarGrillas(PRONOSTICO);
    let comparados = 0;
    for (const l of PRONOSTICO.lugares) {
      const porLugar = mensajeDelDia(PRONOSTICO, { tipo: "lugar", id: l.id }, grillas, ONCE_UTC, BAJA);
      const porCelda = mensajeDelDia(PRONOSTICO, { tipo: "celda", fila: l.fila, columna: l.columna, cerca: l.nombre }, grillas, ONCE_UTC, BAJA);
      assert.deepEqual(porCelda.aviso, porLugar.aviso, l.id);
      if (porCelda.texto) {
        comparados += 1;
        assert.ok(porCelda.texto.includes(`en tu zona (cerca de ${textoSms(l.nombre)})`));
      }
    }
    assert.ok(comparados > 0);
  });
});

describe("POST /api/suscribir", () => {
  it("con lugar y consentimiento guarda sms:<teléfono> y manda la bienvenida (simulada)", async () => {
    const p = await conPronostico();
    const r = await p.pedir("/api/suscribir", postJson({ telefono: "987 654 321", lugar: "huaraz", consentimiento: true }));
    assert.equal(r.status, 200);
    const b = await r.json();
    assert.deepEqual(b, { ok: true, telefono: "+51 9** *** 321", nombre: "Huaraz", proveedor: "simulado", sms_bienvenida: true });
    const sub = p.env.SUBS.json("sms:+51987654321");
    assert.deepEqual(sub.objetivo, { tipo: "lugar", id: "huaraz" });
    assert.equal(sub.consentimiento.fecha, sub.desde);
    assert.match(sub.consentimiento.texto, /SMS/);
    assert.deepEqual(p.env.SUBS.datos.get("sms:+51987654321").metadata, { o: { tipo: "lugar", id: "huaraz" } });
    const log = smslog(p.env);
    assert.equal(log.length, 1);
    assert.equal(log[0].telefono, "+51987654321");
    assert.ok(log[0].texto.length <= 300);
    assert.equal(p.red.llamadas.length, 0, "el simulador no usa la red");
  });

  it("con lat/lon guarda la celda de 3 km y el lugar más cercano", async () => {
    const p = await conPronostico();
    const r = await p.pedir("/api/suscribir", postJson({ telefono: "912345678", lat: -9.53, lon: -77.53, consentimiento: true }));
    assert.equal(r.status, 200);
    assert.equal((await r.json()).nombre, "tu zona (cerca de Huaraz)");
    const sub = p.env.SUBS.json("sms:+51912345678");
    assert.equal(sub.objetivo.tipo, "celda");
    assert.equal(sub.objetivo.cerca, "Huaraz");
    assert.deepEqual(sub.ubicacion, { lat: -9.53, lon: -77.53 });
  });

  it("fuera de la grilla → 422 fuera_de_cobertura, sin guardar", async () => {
    const p = await conPronostico();
    const r = await p.pedir("/api/suscribir", postJson({ telefono: "912345678", lat: -12.05, lon: -77.04, consentimiento: true }));
    assert.equal(r.status, 422);
    assert.equal((await r.json()).fuera_de_cobertura, true);
    assert.equal(p.env.SUBS.datos.has("sms:+51912345678"), false);
  });

  for (const [caso, cuerpo, patron] of [
    ["sin consentimiento", { telefono: "987654321", lugar: "huaraz" }, /consentimiento/],
    ["consentimiento no booleano", { telefono: "987654321", lugar: "huaraz", consentimiento: "si" }, /consentimiento/],
    ["teléfono inválido", { telefono: "12345", lugar: "huaraz", consentimiento: true }, /celular/],
    ["lugar desconocido", { telefono: "987654321", lugar: "lima", consentimiento: true }, /lima/],
    ["ni lugar ni ubicación", { telefono: "987654321", consentimiento: true }, /lugar/],
  ]) {
    it(`400 ${caso}, sin guardar ni enviar`, async () => {
      const p = await conPronostico();
      const r = await p.pedir("/api/suscribir", postJson(cuerpo));
      assert.equal(r.status, 400);
      assert.match((await r.json()).error, patron);
      assert.equal([...p.env.SUBS.datos.keys()].filter((k) => k.startsWith("sms")).length, 0);
    });
  }

  it("503 si no hay pronóstico publicado", async () => {
    const r = await crearPrueba().pedir("/api/suscribir", postJson({ telefono: "987654321", lugar: "huaraz", consentimiento: true }));
    assert.equal(r.status, 503);
  });

  it("límite por IP: el pedido 11 de la hora → 429", async () => {
    const p = await conPronostico();
    for (let i = 0; i < 10; i++) {
      const r = await p.pedir("/api/suscribir", postJson({ telefono: `98765432${i}`, lugar: "huaraz", consentimiento: true }));
      assert.equal(r.status, 200);
    }
    const r = await p.pedir("/api/suscribir", postJson({ telefono: "912345678", lugar: "huaraz", consentimiento: true }));
    assert.equal(r.status, 429);
    const otraIp = await p.pedir("/api/suscribir", postJson({ telefono: "912345678", lugar: "huaraz", consentimiento: true }, "198.51.100.1"));
    assert.equal(otraIp.status, 200);
  });

  it("límite por teléfono: 5 por hora aunque cambie la IP", async () => {
    const p = await conPronostico();
    for (let i = 0; i < 5; i++) {
      const r = await p.pedir("/api/suscribir", postJson({ telefono: "987654321", lugar: "huaraz", consentimiento: true }, `198.51.100.${i}`));
      assert.equal(r.status, 200);
    }
    const r = await p.pedir("/api/suscribir", postJson({ telefono: "987654321", lugar: "caraz", consentimiento: true }, "198.51.100.99"));
    assert.equal(r.status, 429);
  });

  it("405 con GET", async () => {
    assert.equal((await crearPrueba().pedir("/api/suscribir")).status, 405);
  });
});

describe("POST /api/baja", () => {
  it("borra la suscripción; responde igual exista o no", async () => {
    const p = await conPronostico();
    await p.pedir("/api/suscribir", postJson({ telefono: "987654321", lugar: "huaraz", consentimiento: true }));
    assert.equal(p.env.SUBS.datos.has("sms:+51987654321"), true);
    const r = await p.pedir("/api/baja", postJson({ telefono: "+51 987 654 321" }));
    assert.equal(r.status, 200);
    assert.deepEqual(await r.json(), { ok: true });
    assert.equal(p.env.SUBS.datos.has("sms:+51987654321"), false);
    const otra = await p.pedir("/api/baja", postJson({ telefono: "911111111" }));
    assert.deepEqual(await otra.json(), { ok: true });
  });

  it("400 con un teléfono inválido", async () => {
    const r = await crearPrueba().pedir("/api/baja", postJson({ telefono: "abc" }));
    assert.equal(r.status, 400);
  });
});

describe("textbee", () => {
  it("con TEXTBEE_API_KEY envía POST /gateway/send-sms con x-api-key, recipients y message", async () => {
    const env = crearEnv({ TEXTBEE_API_KEY: "clave-de-prueba", TEXTBEE_DEVICE_ID: "dispositivo-1" });
    const p = await conPronostico({ env });
    const r = await p.pedir("/api/suscribir", postJson({ telefono: "987654321", lugar: "huaraz", consentimiento: true }));
    assert.equal((await r.json()).proveedor, "textbee");
    assert.equal(p.red.llamadas.length, 1);
    const l = p.red.llamadas[0];
    assert.equal(l.url, "https://api.textbee.dev/api/v1/gateway/send-sms");
    assert.equal(l.headers["x-api-key"], "clave-de-prueba");
    assert.deepEqual(l.payload.recipients, ["+51987654321"]);
    assert.equal(l.payload.deviceId, "dispositivo-1");
    assert.ok(l.payload.message.length <= 300);
    assert.equal(smslog(env).length, 0);
  });

  it("un error del proveedor no rompe la suscripción", async () => {
    const env = crearEnv({ TEXTBEE_API_KEY: "clave-de-prueba" });
    const p = await conPronostico({ env, responder: () => ({ status: 401, body: { error: "bad key" } }) });
    const r = await p.pedir("/api/suscribir", postJson({ telefono: "987654321", lugar: "huaraz", consentimiento: true }));
    assert.equal(r.status, 200);
    assert.equal((await r.json()).sms_bienvenida, false);
    assert.equal(env.SUBS.datos.has("sms:+51987654321"), true);
  });

  it("enviador simulado si no hay clave", () => {
    assert.equal(crearEnviador(crearEnv(), async () => new Response(), Date.now).nombre, "simulado");
  });
});

async function correrCron(p, scheduledTime = ONCE_UTC) {
  const ctx = crearCtx();
  await p.worker.scheduled({ scheduledTime, cron: "0 11 * * *", noRetry() {} }, p.env, ctx);
  assert.equal(ctx.promesas.length, 1, "el trabajo va en ctx.waitUntil");
  await ctx.terminar();
}

/** Suscribe teléfonos a lugares y borra los SMS de bienvenida del registro simulado. */
async function suscritos(p, pares) {
  for (const [i, [tel, lugar]] of pares.entries()) {
    const r = await p.pedir("/api/suscribir", postJson({ telefono: tel, lugar, consentimiento: true }, `192.0.2.${i}`));
    assert.equal(r.status, 200);
  }
  for (const k of [...p.env.SUBS.datos.keys()]) if (k.startsWith("smslog:")) p.env.SUBS.datos.delete(k);
}

/** Lugares de la muestra con y sin peligro en la ventana de la corrida de las 11:00 UTC. */
function lugaresPorPeligro() {
  const con = [];
  const sin = [];
  for (const l of PRONOSTICO.lugares) {
    (mensajeDelDia(PRONOSTICO, { tipo: "lugar", id: l.id }, {}, ONCE_UTC, BAJA).texto ? con : sin).push(l.id);
  }
  return { con, sin };
}

describe("cron diario 11:00 UTC (SMS)", () => {
  it("selección: fresco < 30 h; MAX_ENVIOS_POR_CORRIDA 1..1000 o 40", () => {
    assert.equal(pronosticoFresco({ generado_utc: PRONOSTICO.generado_utc }, GEN + 29.99 * H), true);
    assert.equal(pronosticoFresco({ generado_utc: PRONOSTICO.generado_utc }, GEN + 30 * H), false);
    assert.equal(maxEnvios("2"), 2);
    assert.equal(maxEnvios("5000"), 1000);
    assert.equal(maxEnvios("x"), 40);
  });

  it("envía a quien tiene peligro, omite a quien no, y no reenvía en una segunda corrida", async () => {
    const { con } = lugaresPorPeligro();
    const p = await conPronostico();
    await suscritos(p, [["987654321", con[0]], ["912345678", con[0]]]);
    await correrCron(p);
    const enviados = smslog(p.env);
    assert.equal(enviados.length, 2);
    for (const e of enviados) assert.ok(e.texto.length <= 300 && e.texto.includes(`BAJA en ${BAJA}`));
    const prog = p.env.FORECAST.json("envio:2026-11-29");
    assert.deepEqual([prog.enviados, prog.fallidos, prog.completo, prog.cursor], [2, 0, true, null]);
    await correrCron(p, ONCE_UTC + 60_000);
    assert.equal(smslog(p.env).length, 2);
  });

  it("sin peligro en el lugar: se omite (no se manda 'sin alertas')", async () => {
    const pron = structuredClone(PRONOSTICO);
    const l = pron.lugares.find((x) => x.id === "huaraz");
    for (const k of Object.keys(l.horario.niveles)) l.horario.niveles[k] = l.horario.niveles[k].map(() => 0);
    const p = crearPrueba();
    const { cuerpoPublicacion, publicarInit } = await import("./helpers.mjs");
    const r = await p.pedir("/api/publicar", publicarInit(cuerpoPublicacion({ pronostico: pron })));
    assert.equal(r.status, 200);
    await suscritos(p, [["987654321", "huaraz"]]);
    await correrCron(p);
    assert.equal(smslog(p.env).length, 0);
    assert.equal(p.env.FORECAST.json("envio:2026-11-29").omitidos, 1);
  });

  it("con más suscriptores que MAX_ENVIOS_POR_CORRIDA, la corrida siguiente sigue desde el cursor", async () => {
    const { con } = lugaresPorPeligro();
    const env = crearEnv({ MAX_ENVIOS_POR_CORRIDA: "2" });
    const p = await conPronostico({ env });
    await suscritos(p, [["911111111", con[0]], ["922222222", con[0]], ["933333333", con[0]]]);
    await correrCron(p);
    assert.equal(smslog(env).length, 2);
    assert.equal(env.FORECAST.json("envio:2026-11-29").completo, false);
    await correrCron(p, ONCE_UTC + 15 * 60_000);
    assert.deepEqual(smslog(env).map((e) => e.telefono).sort(), ["+51911111111", "+51922222222", "+51933333333"]);
    assert.equal(env.FORECAST.json("envio:2026-11-29").completo, true);
  });

  it("no envía si el pronóstico tiene 30 h o más, ni si no hay nada publicado", async () => {
    const { con } = lugaresPorPeligro();
    const p = await conPronostico();
    await suscritos(p, [["987654321", con[0]]]);
    await correrCron(p, GEN + 30 * H);
    assert.equal(smslog(p.env).length, 0);
    const vacio = crearPrueba();
    await correrCron(vacio);
    assert.equal(vacio.env.FORECAST.datos.size, 0);
  });

  it("textbee: un fallo se cuenta y el resto sigue", async () => {
    const { con } = lugaresPorPeligro();
    const env = crearEnv({ TEXTBEE_API_KEY: "k" });
    const p = await conPronostico({ env });
    await suscritos(p, [["911111111", con[0]], ["922222222", con[0]]]);
    const n0 = p.red.llamadas.length;
    const q = crearPrueba({ env, responder: (l) => (l.payload.recipients[0] === "+51911111111" ? { status: 500, body: {} } : { status: 201, body: {} }) });
    await correrCron(q);
    assert.equal(n0, 2, "dos bienvenidas");
    assert.equal(q.red.llamadas.length, 2);
    const prog = env.FORECAST.json("envio:2026-11-29");
    assert.deepEqual([prog.enviados, prog.fallidos], [1, 1]);
  });
});

describe("selección de proveedor SMS", () => {
  const f = async () => new Response();
  const TW = { TWILIO_ACCOUNT_SID: "AC123", TWILIO_AUTH_TOKEN: "tok", TWILIO_FROM: "+15005550006" };
  const SG = { SMSGATE_USER: "usuario", SMSGATE_PASSWORD: "clave" };
  for (const [caso, extra, esperado] of [
    ["nada → simulado", {}, "simulado"],
    ["solo textbee", { TEXTBEE_API_KEY: "k" }, "textbee"],
    ["SMSGate gana a textbee", { ...SG, TEXTBEE_API_KEY: "k" }, "smsgate"],
    ["SMSGate gana a todos (primero)", { ...TW, ...SG, TEXTBEE_API_KEY: "k" }, "smsgate"],
    ["SMSGate gana a Twilio", { ...TW, ...SG }, "smsgate"],
    ["Twilio gana a textbee", { ...TW, TEXTBEE_API_KEY: "k" }, "twilio"],
    ["SMSGate incompleto cae a Twilio", { ...TW, SMSGATE_USER: "u" }, "twilio"],
    ["Twilio con Messaging Service en vez de número", { TWILIO_ACCOUNT_SID: "AC1", TWILIO_AUTH_TOKEN: "t", TWILIO_MESSAGING_SERVICE_SID: "MG1" }, "twilio"],
    ["Twilio incompleto (sin remitente) no se usa", { TWILIO_ACCOUNT_SID: "AC1", TWILIO_AUTH_TOKEN: "t" }, "simulado"],
    ["SMSGate incompleto (sin contraseña) no se usa", { SMSGATE_USER: "u" }, "simulado"],
  ]) {
    it(caso, () => assert.equal(crearEnviador(crearEnv(extra), f, Date.now).nombre, esperado));
  }
});

describe("Twilio", () => {
  it("POST form-encoded a /Accounts/{SID}/Messages.json con Basic SID:token, To, From y Body", async () => {
    const env = crearEnv({ TWILIO_ACCOUNT_SID: "AC123", TWILIO_AUTH_TOKEN: "secreto", TWILIO_FROM: "+15005550006" });
    const p = await conPronostico({ env, responder: () => ({ status: 201, body: { sid: "SM1" } }) });
    const r = await p.pedir("/api/suscribir", postJson({ telefono: "987654321", lugar: "huaraz", consentimiento: true }));
    const b = await r.json();
    assert.equal(b.proveedor, "twilio");
    assert.equal(b.sms_bienvenida, true);
    assert.equal(p.red.llamadas.length, 1);
    const l = p.red.llamadas[0];
    assert.equal(l.url, "https://api.twilio.com/2010-04-01/Accounts/AC123/Messages.json");
    assert.equal(l.headers.Authorization, `Basic ${btoa("AC123:secreto")}`);
    assert.equal(l.headers["Content-Type"], "application/x-www-form-urlencoded");
    assert.equal(l.payload.To, "+51987654321");
    assert.equal(l.payload.From, "+15005550006");
    assert.equal(l.payload.MessagingServiceSid, undefined);
    assert.ok(l.payload.Body.length > 0 && l.payload.Body.length <= 300);
    assert.equal(smslog(env).length, 0);
  });

  it("con TWILIO_MESSAGING_SERVICE_SID manda MessagingServiceSid en vez de From", async () => {
    const env = crearEnv({ TWILIO_ACCOUNT_SID: "AC9", TWILIO_AUTH_TOKEN: "t", TWILIO_MESSAGING_SERVICE_SID: "MG42" });
    const p = await conPronostico({ env });
    await p.pedir("/api/suscribir", postJson({ telefono: "987654321", lugar: "huaraz", consentimiento: true }));
    const l = p.red.llamadas[0];
    assert.equal(l.payload.MessagingServiceSid, "MG42");
    assert.equal(l.payload.From, undefined);
  });

  it("un error de Twilio devuelve ok:false con el estado y no rompe la suscripción", async () => {
    const env = crearEnv({ TWILIO_ACCOUNT_SID: "AC1", TWILIO_AUTH_TOKEN: "t", TWILIO_FROM: "+1500" });
    const p = await conPronostico({ env, responder: () => ({ status: 400, body: { code: 21608, message: "unverified" } }) });
    const r = await p.pedir("/api/suscribir", postJson({ telefono: "987654321", lugar: "huaraz", consentimiento: true }));
    assert.equal(r.status, 200);
    assert.equal((await r.json()).sms_bienvenida, false);
    const res = await crearEnviador(env, p.red.fetch ?? (async () => new Response("x", { status: 400 })), Date.now).enviar("+51987654321", "hola");
    assert.equal(res.ok, false);
    assert.equal(res.status, 400);
  });
});

describe("SMSGate (SMS Gateway for Android)", () => {
  it("POST JSON a la nube oficial /3rdparty/v1/messages con Basic usuario:clave, textMessage.text y phoneNumbers", async () => {
    const env = crearEnv({ SMSGATE_USER: "usuario", SMSGATE_PASSWORD: "clave" });
    const p = await conPronostico({ env, responder: () => ({ status: 202, body: { id: "m1", state: "Pending" } }) });
    const r = await p.pedir("/api/suscribir", postJson({ telefono: "987654321", lugar: "huaraz", consentimiento: true }));
    const b = await r.json();
    assert.equal(b.proveedor, "smsgate");
    assert.equal(b.sms_bienvenida, true);
    const l = p.red.llamadas[0];
    assert.equal(l.url, "https://api.sms-gate.app/3rdparty/v1/messages");
    assert.equal(l.headers.Authorization, `Basic ${btoa("usuario:clave")}`);
    assert.equal(l.headers["Content-Type"], "application/json");
    assert.deepEqual(l.payload.phoneNumbers, ["+51987654321"]);
    assert.ok(l.payload.textMessage.text.length > 0 && l.payload.textMessage.text.length <= 300);
    assert.equal(l.payload.message, undefined, "el campo message está obsoleto");
    assert.equal(smslog(env).length, 0);
  });

  it("SMSGATE_URL (servidor propio o local) reemplaza la base, con o sin barra final", async () => {
    const env = crearEnv({ SMSGATE_USER: "u", SMSGATE_PASSWORD: "p", SMSGATE_URL: "https://sms.ejemplo.pe/api/3rdparty/v1/" });
    const p = await conPronostico({ env });
    await p.pedir("/api/suscribir", postJson({ telefono: "987654321", lugar: "huaraz", consentimiento: true }));
    assert.equal(p.red.llamadas[0].url, "https://sms.ejemplo.pe/api/3rdparty/v1/messages");
  });
});
