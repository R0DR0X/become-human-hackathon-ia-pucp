# cloudflare/ · Worker de Nina Alerta

Un solo Worker de Cloudflare (`nina-alerta`, TypeScript) que:

1. sirve la web estática de `app/web/` como *static assets* (productor en `/`, autoridad en `/autoridad/`);
2. responde la API del pronóstico en `/api/*` (la web la lee; el motor `app/engine` publica en ella);
3. recibe altas y bajas de avisos por SMS (`/api/suscribir`, `/api/baja`);
4. con un cron diario a las 11:00 UTC (06:00 en Perú) envía un SMS a cada suscriptor que tenga peligro ese día.

El motor (PyTorch, ~280 MB de pesos) no corre en Workers: corre en la PC siempre encendida y publica su JSON en
`POST /api/publicar` (ver `app/engine/README.md`, "Publicación en el Worker", y L72 en `odd/tasks/model-iteration.md`).

```
wrangler.jsonc            config: assets ../app/web, KV SUBS y FORECAST, cron, secretos requeridos, observabilidad
worker-configuration.d.ts tipos de Env y del runtime (generado: `npm run types`; no editar a mano)
src/index.ts              entrada: fetch (rutea /api) + scheduled (cron)
src/api.ts                GET /api/pronostico, /api/boletines, /api/boletin/:lugar · POST /api/publicar
src/validar.ts            validación del cuerpo de /api/publicar
src/suscripcion.ts        POST /api/suscribir y /api/baja: teléfono, consentimiento, lugar o celda, límites
src/sms.ts                número peruano, texto GSM-7 ≤ 300, proveedor SMSGate, Twilio, textbee o simulado
src/alertas.ts            aviso del día: celda más cercana, peor peligro en 24 h, texto del SMS
src/cron.ts               envío diario por SMS: frescura, cursor por día, máx. por corrida
src/store.ts              claves y formato en KV
src/http.ts · config.ts   respuestas JSON, lectura acotada del cuerpo, comparación en tiempo constante; constantes
test/                     node --test con KV y fetch falsos (sin red)
```

## Desarrollo y pruebas

Requiere Node ≥ 20 y `npm install` en esta carpeta (solo `wrangler`, `typescript` y `esbuild`, el mismo que trae
wrangler; ~335 MB en `node_modules`, casi todo el binario de `workerd`).

```
npm test              # node --test test/*.test.mjs (KV en memoria, fetch falso, reloj fijo)
npm run typecheck     # wrangler types --check && tsc --noEmit
npm run build         # wrangler deploy --dry-run --outdir .wrangler/dry-run (empaqueta, no sube nada)
npm run check         # las tres
cp .dev.vars.example .dev.vars && npx wrangler dev   # local en http://127.0.0.1:8787 con KV simulado
```

Los tests corren en Node con un hook (`test/registrar.mjs`) que transpila `src/*.ts` con esbuild, porque el Node de
esta PC no trae *type stripping*. No se usa `@cloudflare/vitest-pool-workers`: su versión actual fija su propio
wrangler/miniflare (una segunda copia de `workerd`, ~150 MB) y el disco está casi lleno. Para revisar el runtime
real, `npx wrangler dev` (local) sirve la web y la API con KV simulado.

Para no enviar telemetría de wrangler: `export WRANGLER_SEND_METRICS=false`.

## API (mismo origen, sin CORS)

Todas las respuestas son JSON con `Content-Type: application/json; charset=utf-8`. Las lecturas exitosas llevan
`Cache-Control: public, max-age=300`; los errores y `POST` llevan `Cache-Control: no-store` (para que la web no
guarde 5 min un 503 y use su respaldo `data/`). Errores: `{"ok": false, "error": "<mensaje en español>"}`.

| Método y ruta | Respuesta |
|---|---|
| `GET /api/pronostico` | 200: el último `pronostico.json` publicado, tal cual (esquema `pronostico-3km` v1). 503 `{"ok": false, "error": "Todavía no hay un pronóstico publicado: el motor (app/engine) aún no llamó a POST /api/publicar."}` si no hay nada. |
| `GET /api/boletines` | 200: `{"emitido_local": "2026-11-28T14:00", "textos": {"<id de lugar>": "<texto>", …, "autoridades": "<texto>"}}` (la forma que lee `app/web`, = `salidas/boletines.json`). 503 sin publicación. |
| `GET /api/boletin/:lugar` | 200: `{"lugar": "huaraz", "emitido_local": "…", "texto": "…"}` (`:lugar` = id de lugar o `autoridades`, sin distinguir mayúsculas). 404 `{"ok": false, "error": "No hay boletín para 'lima'", "lugares": [...]}`; 400 id inválido; 503 sin publicación. |
| `POST /api/publicar` | Ver abajo. |

`HEAD` funciona igual que `GET` sin cuerpo; otros métodos → 405 con `Allow`. Otra ruta bajo `/api/` → 404 JSON.

### `POST /api/publicar` (lo llama `python -m app.engine publicar`)

- Cabeceras: `Authorization: Bearer <PUBLISH_TOKEN>` (comparación en tiempo constante sobre SHA-256),
  `Content-Type: application/json; charset=utf-8`.
- Cuerpo: `{"pronostico": {...}, "boletines": {"emitido_local", "textos"}, "generado": "YYYY-MM-DDTHH:MM:SSZ"}`.
- Orden de chequeos y respuestas:
  1. sin el secreto `PUBLISH_TOKEN` configurado en el Worker → **503**;
  2. sin `Authorization: Bearer …` o con otro token → **401** `{"ok": false, "error": "Token inválido o ausente (Authorization: Bearer <PUBLISH_TOKEN>)"}`;
  3. cuerpo de 5 000 000 bytes o más (por `Content-Length` o contando al leer) → **413**;
  4. no es JSON UTF-8, o la forma no cuadra → **400** `{"ok": false, "error": "Cuerpo inválido: <campo y motivo>"}`.
     Se exige: `generado` con formato `YYYY-MM-DDTHH:MM:SSZ`; `pronostico.esquema == "pronostico-3km"`,
     `version == 1`, `generado_utc` ISO UTC, `horas_utc` no vacía y `horas_local` del mismo largo, `grilla`,
     `peligros` no vacío, `lugares[]` no vacía con `id` (`[a-z0-9_]{1,40}`, sin repetir) y `nombre`;
     `boletines.emitido_local` y `boletines.textos` no vacíos (claves `[a-z0-9_]`, textos no vacíos) y un boletín
     por cada lugar. La validación completa del esquema la hace el motor (`outputs.validate`) antes de enviar.
  5. OK → guarda en KV `FORECAST` y responde **200** `{"ok": true, "generado": "<el generado recibido>"}`.
- Un 400/401/413 no toca KV: la web y los avisos siguen con la última publicación buena.

`publicar.py` reintenta solo ante 5xx, 429 o red; 401/403 y otros 4xx fallan al tiro con el mensaje del Worker.

### KV

| Namespace | Clave | Valor |
|---|---|---|
| `FORECAST` | `pronostico` | `pronostico.json` (texto JSON) |
| `FORECAST` | `boletines` | `{"emitido_local", "textos"}` |
| `FORECAST` | `meta` | `{generado, generado_utc, emitido_local, lugares: [{id, nombre}], boletines_ids, recibido}` |
| `FORECAST` | `envio:<YYYY-MM-DD>` | avance del cron de ese día (UTC), expira a los 3 días |
| `SUBS` | `sms:<+519XXXXXXXX>` | `{telefono, objetivo, nombre, ubicacion, consentimiento: {texto, fecha}, desde, actualizado}`, metadata `{o: objetivo}` |
| `SUBS` | `smslog:<hora ISO>:<teléfono>` | SMS del proveedor simulado `{telefono, texto, hora}`, expira a los 7 días |
| `SUBS` | `rl:<ip:… o tel:…>:<hora>` | contador del límite de pedidos, expira en ~1 h |

## Avisos por SMS

**Proveedor elegido por los secretos que existan** (`crearEnviador` en `src/sms.ts`), en este orden:

1. **[SMSGate](https://docs.sms-gate.app/)** (código abierto, nube gratis, app Android + SIM peruana):
   `SMSGATE_USER`, `SMSGATE_PASSWORD` y opcional `SMSGATE_URL` (por defecto `https://api.sms-gate.app/3rdparty/v1`).
   `POST {base}/messages` con Basic y `{"textMessage": {"text": "…"}, "phoneNumbers": ["+519XXXXXXXX"]}`.
2. **Twilio** (no necesita celular; la cuenta de prueba trae crédito y solo envía a números verificados):
   `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN` y `TWILIO_FROM` o `TWILIO_MESSAGING_SERVICE_SID`.
   `POST https://api.twilio.com/2010-04-01/Accounts/{SID}/Messages.json` (form, Basic SID:token).
3. **[textbee](https://github.com/textbee/textbee)** (app Android, 50 SMS/día y 300/mes gratis): `TEXTBEE_API_KEY` y
   opcional `TEXTBEE_DEVICE_ID`; `POST https://api.textbee.dev/api/v1/gateway/send-sms` con `x-api-key`.

**Sin secretos se usa un proveedor simulado**: cada SMS se guarda en
`SUBS` `smslog:*` y se loguea (`sms_simulado`), así la demo funciona de punta a punta sin gastar SMS. Todos están
detrás de la misma interfaz (`EnviadorSms` en `src/sms.ts`); cambiar a otro proveedor es escribir otro `enviar`.

### `POST /api/suscribir`

`{"telefono": "987 654 321", "lugar": "huaraz", "consentimiento": true}` o, en lugar de `lugar`,
`{"lat": -9.53, "lon": -77.53}` (la ubicación del navegador).

- `consentimiento` tiene que ser exactamente `true` (casilla en la web); se guarda el texto aceptado y la fecha.
- `telefono`: celular peruano; acepta espacios, guiones, `+51`, `51` o `0051`; se guarda como `+519XXXXXXXX`.
- `lat`/`lon` → la celda de 3 km más cercana de la grilla (y el lugar con nombre más cercano como referencia).
  Fuera de la grilla (solo cubre el Callejón de Huaylas y Conchucos) → `422 {"fuera_de_cobertura": true}`.
- Guarda `sms:<teléfono>` (una suscripción por número; volver a suscribirse cambia el lugar) y manda un SMS de
  bienvenida. Responde `{ok, telefono (enmascarado), nombre, proveedor, sms_bienvenida}`.
- Límites: 10 pedidos por IP y 5 por teléfono por hora (`429`), en KV.

### `POST /api/baja`

`{"telefono": "987654321"}` → borra `sms:<teléfono>`. Responde `{"ok": true}` exista o no la suscripción (no
revela qué números están suscritos). La página `/baja/` de la web llama a este endpoint; cada SMS trae el enlace.

## Cron diario (11:00 UTC = 06:00 en Perú)

`scheduled` deja el trabajo en `ctx.waitUntil`:

1. lee `meta`; si no hay publicación, o si `pronostico.generado_utc` tiene **30 h o más**, no envía nada (log);
2. si `envio:<fecha UTC>` ya está completo, no reenvía (los cron son "al menos una vez");
3. lista `SUBS` `sms:*` (el objetivo sale de la metadata) y, para cada uno, busca el **peor peligro de las
   próximas 24 h** (helada, incendio, viento, aire seco) en su lugar o en su celda (decodifica las grillas solo si
   hay suscriptores por ubicación);
4. **solo si hay al menos nivel 1 (moderado)** manda un SMS de ≤ 300 caracteres (2 segmentos GSM-7, sin tildes):
   `Nina Alerta: HELADA ALTO (nivel 2 de 3) en Huaraz desde lun 8, 02:00. Cubre o riega tus cultivos en la tarde y
   guarda a las crias. BAJA en nina-alerta.rodrigopianto2005.workers.dev/baja`. **Sin peligro no se manda nada**
   (decisión: no gastar el cupo gratis del proveedor y no acostumbrar a la gente a ignorar los SMS); se cuenta como
   `omitidos`;
5. como mucho `MAX_ENVIOS_POR_CORRIDA` (var, 40) suscriptores por corrida, por el límite de 50 subrequests del plan
   gratis. El cursor queda en `envio:<fecha>`: si hay más suscriptores, agregar corridas el mismo día, p. ej.
   `"crons": ["0 11 * * *", "15 11 * * *"]`, y cada corrida sigue donde quedó;
6. log final `cron_resumen` con `proveedor`, `enviados`, `fallidos`, `omitidos` y si quedan pendientes.

Probar en local: `npx wrangler dev --test-scheduled` y `curl "http://127.0.0.1:8787/__scheduled?cron=0+11+*+*+*"`
(sin secretos de proveedor los SMS quedan en `smslog:*`).

## Assets

- `assets.directory = ../app/web`; `html_handling` por defecto (`auto-trailing-slash`): `/autoridad` → redirección
  307 a `/autoridad/` (comprobado con `wrangler dev`); `not_found_handling` por defecto (`none`), sin modo
  single-page-application.
- `run_worker_first: ["/api/*"]`: el resto se sirve directo desde los assets sin invocar al Worker.
  Una ruta que no es asset llega al Worker y responde 404 "No encontrado".
- **Excluir `tests/` y `README.md` de la web:** wrangler no tiene opción en `wrangler.jsonc`; se hace con un
  archivo `app/web/.assetsignore` (sintaxis de `.gitignore`, en la raíz del directorio de assets) con:
  ```
  tests/
  README.md
  ```
  No está creado (este trabajo no toca `app/web`); hoy el dry-run sube 29 archivos (30 KiB), incluidos esos.

## Desplegar (pasos humanos; nada de esto está hecho)

Desde `cloudflare/`, con `npm install` hecho:

1. **Cuenta**: `npx wrangler login` (abre el navegador) y `npx wrangler whoami`.
2. **KV**: crear los dos namespaces y pegar cada `id` impreso en `wrangler.jsonc` en lugar de
   `REEMPLAZAR_CON_ID_KV_SUBS` / `REEMPLAZAR_CON_ID_KV_FORECAST`:
   ```
   npx wrangler kv namespace create SUBS
   npx wrangler kv namespace create FORECAST
   ```
3. **Secretos** (cada comando pide el valor sin mostrarlo):
   ```
   openssl rand -hex 32            # generar PUBLISH_TOKEN
   npx wrangler secret put PUBLISH_TOKEN
   npx wrangler secret put TWILIO_ACCOUNT_SID  # opcional (Twilio): sin proveedor los SMS se simulan
   npx wrangler secret put TWILIO_AUTH_TOKEN
   npx wrangler secret put TWILIO_FROM         # o TWILIO_MESSAGING_SERVICE_SID
   # alternativas: SMSGATE_USER + SMSGATE_PASSWORD, o TEXTBEE_API_KEY (+ TEXTBEE_DEVICE_ID)
   npx wrangler secret list
   ```
4. **Deploy**: `npm run check` y luego `npx wrangler deploy`. Anotar la URL
   (`https://nina-alerta.<subdominio>.workers.dev`). El cron puede tardar hasta 15 min en activarse.
5. **Motor**: en `~/.config/nina-alerta/nina-alerta.env` (ver `app/engine/README.md`) poner
   `NINA_WORKER_URL=https://nina-alerta.<subdominio>.workers.dev` y `NINA_PUBLISH_TOKEN=<el mismo PUBLISH_TOKEN>`;
   probar con `.venv/bin/python -m app.engine publicar --dry-run` y luego `publicar`. Comprobar
   `curl -s $NINA_WORKER_URL/api/boletines | head -c 200`.
6. Ver logs: `npx wrangler tail` o Workers Logs en el panel (observabilidad activada, muestreo 100 %).

## Límites del plan gratis (Workers Free)

Valores de la referencia de Cloudflare incluida en `.skills/` (no consultados en vivo; confirmar en
<https://developers.cloudflare.com/workers/platform/limits/> y `/kv/platform/limits/`):

| Recurso | Límite gratis | Uso esperado |
|---|---|---|
| Invocaciones del Worker | 100 000 / día | solo `/api/*` y el cron; los assets servidos directo no invocan al Worker |
| CPU por invocación | 10 ms | publicar ~100 KB de JSON está bien; un cuerpo cerca de 5 MB (`--campos`) podría pasarse |
| Subrequests por invocación | 50 | de ahí `MAX_ENVIOS_POR_CORRIDA = 40` |
| Cron triggers | pocos por cuenta (la referencia dice 3 por Worker) | 1 (11:00 UTC) |
| KV lecturas | 100 000 / día | 1–3 por pedido a la API |
| KV escrituras | 1 000 / día (1 por segundo por clave) | 3 por publicación (4/día), 1 por suscripción o cambio, 1 por corrida del cron |
| KV borrados / listados | 1 000 / día cada uno | bajas / ~1 listado por corrida |
| SMS (SMSGate gratis con un celular Android; crédito de prueba de Twilio; o textbee: 50 / día, 300 / mes) | según proveedor | 1 por suscriptor con peligro + 1 de bienvenida |
| KV tamaño de valor | 25 MiB | el Worker corta en 5 MB |
| KV consistencia | eventual, hasta ~60 s entre regiones | una publicación nueva puede tardar ~1 min en verse en todas partes |
| Assets | 20 000 archivos, 25 MiB por archivo | 29 archivos |

