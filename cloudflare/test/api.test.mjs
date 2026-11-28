import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  BOLETINES,
  GENERADO,
  PRONOSTICO,
  TOKEN_PUBLICAR,
  crearEnv,
  crearPrueba,
  cuerpoPublicacion,
  publicarInit,
  publicarMuestra,
} from "./helpers.mjs";

const JSON_CT = "application/json; charset=utf-8";
const LIMITE = 5_000_000;

async function sinCambios(prueba, fn) {
  const antes = prueba.env.FORECAST.escrituras;
  await fn();
  assert.equal(prueba.env.FORECAST.escrituras, antes, "no debe escribir en FORECAST");
  assert.equal(prueba.env.FORECAST.datos.size, 0, "FORECAST debe seguir vacío");
}

describe("POST /api/publicar: autenticación", () => {
  for (const [caso, init] of [
    ["sin Authorization", publicarInit(cuerpoPublicacion(), null)],
    ["token incorrecto", publicarInit(cuerpoPublicacion(), "otro-token")],
    ["token con un carácter de más", publicarInit(cuerpoPublicacion(), TOKEN_PUBLICAR + "x")],
    ["esquema que no es Bearer", publicarInit(cuerpoPublicacion(), null, { Authorization: `Basic ${TOKEN_PUBLICAR}` })],
  ]) {
    it(`401 ${caso}, sin tocar KV`, async () => {
      const p = crearPrueba();
      await sinCambios(p, async () => {
        const r = await p.pedir("/api/publicar", init);
        assert.equal(r.status, 401);
        assert.equal(r.headers.get("Content-Type"), JSON_CT);
        assert.equal(r.headers.get("Cache-Control"), "no-store");
        const b = await r.json();
        assert.equal(b.ok, false);
        assert.match(b.error, /Token inválido o ausente/);
      });
    });
  }

  it("503 si el Worker no tiene PUBLISH_TOKEN (nunca acepta sin secreto)", async () => {
    const p = crearPrueba({ env: crearEnv({ PUBLISH_TOKEN: undefined }) });
    await sinCambios(p, async () => {
      const r = await p.pedir("/api/publicar", publicarInit(cuerpoPublicacion(), ""));
      assert.equal(r.status, 503);
      assert.match((await r.json()).error, /PUBLISH_TOKEN/);
    });
  });

  it("405 con GET", async () => {
    const r = await crearPrueba().pedir("/api/publicar");
    assert.equal(r.status, 405);
    assert.equal(r.headers.get("Allow"), "POST");
  });
});

describe("POST /api/publicar: cuerpo", () => {
  it("200 con el cuerpo de app/engine/publicar.py y guarda pronóstico, boletines y meta", async () => {
    const p = crearPrueba();
    const r = await p.pedir("/api/publicar", publicarInit(cuerpoPublicacion()));
    assert.equal(r.status, 200);
    assert.equal(r.headers.get("Content-Type"), JSON_CT);
    assert.deepEqual(await r.json(), { ok: true, generado: GENERADO });
    assert.deepEqual(p.env.FORECAST.json("pronostico"), PRONOSTICO);
    assert.deepEqual(p.env.FORECAST.json("boletines"), BOLETINES);
    const meta = p.env.FORECAST.json("meta");
    assert.equal(meta.generado, GENERADO);
    assert.equal(meta.generado_utc, PRONOSTICO.generado_utc);
    assert.equal(meta.emitido_local, BOLETINES.emitido_local);
    assert.deepEqual(meta.lugares, PRONOSTICO.lugares.map((l) => ({ id: l.id, nombre: l.nombre })));
    assert.deepEqual(meta.boletines_ids, Object.keys(BOLETINES.textos));
  });

  const malos = [
    ["no es JSON", "{pronostico:"],
    ["UTF-8 inválido", new Uint8Array([0x7b, 0xff, 0x7d])],
    ["no es objeto", "[1,2]"],
    ["falta generado", cuerpoPublicacion({ generado: undefined })],
    ["generado sin formato", cuerpoPublicacion({ generado: "2026-11-28 23:15" })],
    ["falta pronostico", cuerpoPublicacion({ pronostico: undefined })],
    ["esquema distinto", cuerpoPublicacion({ pronostico: { ...PRONOSTICO, esquema: "otro" } })],
    ["versión distinta", cuerpoPublicacion({ pronostico: { ...PRONOSTICO, version: 2 } })],
    ["sin lugares", cuerpoPublicacion({ pronostico: { ...PRONOSTICO, lugares: [] } })],
    ["id de lugar inválido", cuerpoPublicacion({ pronostico: { ...PRONOSTICO, lugares: [{ id: "../x", nombre: "X" }] } })],
    ["falta boletines", cuerpoPublicacion({ boletines: undefined })],
    ["textos vacío", cuerpoPublicacion({ boletines: { emitido_local: "2026-11-28T14:00", textos: {} } })],
    ["texto vacío", cuerpoPublicacion({ boletines: { ...BOLETINES, textos: { ...BOLETINES.textos, huaraz: " " } } })],
    ["lugar sin boletín", cuerpoPublicacion({ boletines: { ...BOLETINES, textos: { autoridades: "x" } } })],
  ];
  for (const [caso, cuerpo] of malos) {
    it(`400 ${caso}, sin tocar KV`, async () => {
      const p = crearPrueba();
      await sinCambios(p, async () => {
        const init = publicarInit(cuerpo instanceof Uint8Array ? "" : cuerpo);
        if (cuerpo instanceof Uint8Array) init.body = cuerpo;
        const r = await p.pedir("/api/publicar", init);
        assert.equal(r.status, 400);
        const b = await r.json();
        assert.equal(b.ok, false);
        assert.ok(b.error.length > 0);
      });
    });
  }

  it("400 con el campo culpable en el mensaje", async () => {
    const p = crearPrueba();
    const r = await p.pedir("/api/publicar", publicarInit(cuerpoPublicacion({ pronostico: { ...PRONOSTICO, esquema: "x" } })));
    assert.equal((await r.json()).error, "Cuerpo inválido: pronostico.esquema debe ser 'pronostico-3km'");
  });

  it("413 cuando el cuerpo pesa 5 MB o más (sin tocar KV); justo por debajo pasa", async () => {
    const base = JSON.stringify(cuerpoPublicacion());
    // Cuerpo válido de exactamente n bytes UTF-8 (la muestra tiene tildes: bytes ≠ caracteres).
    const relleno = (n) => base.slice(0, -1) + " ".repeat(n - new TextEncoder().encode(base).length) + "}";
    const p = crearPrueba();
    await sinCambios(p, async () => {
      const r = await p.pedir("/api/publicar", publicarInit(relleno(LIMITE)));
      assert.equal(r.status, 413);
      assert.match((await r.json()).error, /menos de 5000000 bytes/);
    });
    const ok = await p.pedir("/api/publicar", publicarInit(relleno(LIMITE - 1)));
    assert.equal(ok.status, 200);
  });

  it("413 por Content-Length antes de leer el cuerpo", async () => {
    const p = crearPrueba();
    await sinCambios(p, async () => {
      const r = await p.pedir("/api/publicar", publicarInit("{}", TOKEN_PUBLICAR, { "Content-Length": String(LIMITE + 10) }));
      assert.equal(r.status, 413);
    });
  });

  it("413 con un cuerpo en stream sin Content-Length", async () => {
    const p = crearPrueba();
    const trozo = new Uint8Array(1_000_000).fill(0x20);
    let n = 0;
    const stream = new ReadableStream({
      pull(c) {
        if (n++ < 6) c.enqueue(trozo);
        else c.close();
      },
    });
    await sinCambios(p, async () => {
      const r = await p.pedir("/api/publicar", { ...publicarInit("{}"), body: stream, duplex: "half" });
      assert.equal(r.status, 413);
    });
  });

  it("la autenticación va antes que el tamaño: 401 aunque el cuerpo sea enorme", async () => {
    const p = crearPrueba();
    const r = await p.pedir("/api/publicar", publicarInit(" ".repeat(LIMITE + 1), "malo"));
    assert.equal(r.status, 401);
  });
});

describe("GET /api/pronostico", () => {
  it("503 con mensaje claro si no hay nada publicado", async () => {
    const r = await crearPrueba().pedir("/api/pronostico");
    assert.equal(r.status, 503);
    assert.equal(r.headers.get("Content-Type"), JSON_CT);
    assert.equal(r.headers.get("Cache-Control"), "no-store");
    assert.equal((await r.json()).error, "Todavía no hay un pronóstico publicado: el motor (app/engine) aún no llamó a POST /api/publicar.");
  });

  it("devuelve el último pronostico.json publicado, JSON con caché de 5 min", async () => {
    const p = crearPrueba();
    await publicarMuestra(p);
    const r = await p.pedir("/api/pronostico");
    assert.equal(r.status, 200);
    assert.equal(r.headers.get("Content-Type"), JSON_CT);
    assert.equal(r.headers.get("Cache-Control"), "public, max-age=300");
    assert.equal(r.headers.get("Access-Control-Allow-Origin"), null);
    assert.deepEqual(await r.json(), PRONOSTICO);
  });

  it("HEAD sin cuerpo y POST 405", async () => {
    const p = crearPrueba();
    await publicarMuestra(p);
    const h = await p.pedir("/api/pronostico", { method: "HEAD" });
    assert.equal(h.status, 200);
    assert.equal(await h.text(), "");
    assert.equal((await p.pedir("/api/pronostico", { method: "POST", body: "{}" })).status, 405);
  });
});

describe("GET /api/boletines y /api/boletin/:lugar", () => {
  it("/api/boletines 503 sin publicación", async () => {
    assert.equal((await crearPrueba().pedir("/api/boletines")).status, 503);
  });

  it("/api/boletines tiene la forma que lee app/web: {emitido_local, textos: {id: texto, autoridades}}", async () => {
    const p = crearPrueba();
    await publicarMuestra(p);
    const r = await p.pedir("/api/boletines");
    assert.equal(r.status, 200);
    assert.equal(r.headers.get("Content-Type"), JSON_CT);
    assert.equal(r.headers.get("Cache-Control"), "public, max-age=300");
    const b = await r.json();
    assert.deepEqual(Object.keys(b).sort(), ["emitido_local", "textos"]);
    assert.equal(b.emitido_local, BOLETINES.emitido_local);
    assert.deepEqual(b.textos, BOLETINES.textos);
    for (const l of PRONOSTICO.lugares) assert.equal(typeof b.textos[l.id], "string");
    assert.equal(typeof b.textos.autoridades, "string");
  });

  it("/api/boletin/huaraz y /api/boletin/autoridades devuelven un texto", async () => {
    const p = crearPrueba();
    await publicarMuestra(p);
    for (const id of ["huaraz", "autoridades", "HUARAZ"]) {
      const r = await p.pedir(`/api/boletin/${id}`);
      assert.equal(r.status, 200);
      assert.equal(r.headers.get("Cache-Control"), "public, max-age=300");
      const b = await r.json();
      assert.deepEqual(b, { lugar: id.toLowerCase(), emitido_local: BOLETINES.emitido_local, texto: BOLETINES.textos[id.toLowerCase()] });
    }
  });

  it("/api/boletin con lugar desconocido 404, con id inválido 400, sin publicación 503", async () => {
    const vacia = crearPrueba();
    assert.equal((await vacia.pedir("/api/boletin/huaraz")).status, 503);
    const p = crearPrueba();
    await publicarMuestra(p);
    const r = await p.pedir("/api/boletin/lima");
    assert.equal(r.status, 404);
    const b = await r.json();
    assert.equal(b.error, "No hay boletín para 'lima'");
    assert.ok(b.lugares.includes("huaraz"));
    assert.equal((await p.pedir("/api/boletin/a%20b")).status, 400);
    assert.equal((await p.pedir("/api/boletin/%E0%A4%A")).status, 400);
  });

  it("rutas desconocidas: /api/x 404 JSON y /otra 404 texto", async () => {
    const p = crearPrueba();
    const a = await p.pedir("/api/x");
    assert.equal(a.status, 404);
    assert.equal(a.headers.get("Content-Type"), JSON_CT);
    const o = await p.pedir("/no-existe");
    assert.equal(o.status, 404);
    assert.equal(await o.text(), "No encontrado");
  });
});
