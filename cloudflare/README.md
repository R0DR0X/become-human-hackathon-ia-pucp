# cloudflare/ · Worker de Nina Alerta

Un solo Worker de Cloudflare (`nina-alerta`, TypeScript) que:

1. sirve la web estática de `app/web/` como *static assets* (productor en `/`, autoridad en `/autoridad/`);
2. responde la API del pronóstico en `/api/*` (la web la lee; el motor `app/engine` publica en ella);
3. atiende el bot de Telegram por webhook en `/telegram/webhook`;
4. con un cron diario a las 11:00 UTC (06:00 en Perú) envía a cada suscriptor el boletín de su lugar.

El motor (PyTorch, ~280 MB de pesos) no corre en Workers: corre en la PC siempre encendida y publica su JSON en
`POST /api/publicar` (ver `app/engine/README.md`, "Publicación en el Worker", y L72 en `odd/tasks/model-iteration.md`).

```
wrangler.jsonc            config: assets ../app/web, KV SUBS y FORECAST, cron, secretos requeridos, observabilidad
worker-configuration.d.ts tipos de Env y del runtime (generado: `npm run types`; no editar a mano)
src/index.ts              entrada: fetch (rutea /api, /telegram) + scheduled (cron)
src/api.ts                GET /api/pronostico, /api/boletines, /api/boletin/:lugar · POST /api/publicar
src/validar.ts            validación del cuerpo de /api/publicar
src/bot.ts                webhook: secreto, ruteo de comandos (interpretar) y respuestas (ejecutar)
src/cron.ts               envío diario: frescura, selección, ritmo, 429/403, avance por día
src/store.ts              claves y formato en KV
src/telegram.ts           cliente mínimo de la Bot API, teclado de lugares, recorte a 4 096
src/textos.ts             textos del bot en español
src/http.ts · config.ts   respuestas JSON, lectura acotada del cuerpo, comparación en tiempo constante; constantes
scripts/telegram-setup.mjs  setWebhook + setMyCommands después del deploy (simula por defecto)
test/                     node --test con KV y Bot API falsos (sin red)
```

## Desarrollo y pruebas

Requiere Node ≥ 20 y `npm install` en esta carpeta (solo `wrangler`, `typescript` y `esbuild`, el mismo que trae
wrangler; ~335 MB en `node_modules`, casi todo el binario de `workerd`).

```
npm test              # node --test test/*.test.mjs (KV en memoria, fetch de Telegram falso, reloj fijo)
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
- Un 400/401/413 no toca KV: la web y el bot siguen con la última publicación buena.

`publicar.py` reintenta solo ante 5xx, 429 o red; 401/403 y otros 4xx fallan al tiro con el mensaje del Worker.

### KV

| Namespace | Clave | Valor |
|---|---|---|
| `FORECAST` | `pronostico` | `pronostico.json` (texto JSON) |
| `FORECAST` | `boletines` | `{"emitido_local", "textos"}` |
| `FORECAST` | `meta` | `{generado, generado_utc, emitido_local, lugares: [{id, nombre}], boletines_ids, recibido}` |
| `FORECAST` | `envio:<YYYY-MM-DD>` | avance del cron de ese día (UTC), expira a los 3 días |
| `SUBS` | `chat:<chat_id>` | `{chat_id, lugar, desde, actualizado}`, metadata `{lugar}`; nada más del usuario |

## Bot de Telegram

Webhook `POST /telegram/webhook`. Telegram manda la cabecera `X-Telegram-Bot-Api-Secret-Token`, que se compara en
tiempo constante con el secreto `TELEGRAM_WEBHOOK_SECRET`: sin cabecera o distinta → 401 (y no se hace nada);
sin el secreto configurado → 503. Con el secreto correcto responde `200 {"ok": true}` al toque y procesa la
actualización en `ctx.waitUntil`. Mensajes en texto plano (sin `parse_mode`), recortados a 4 096 caracteres.

| Comando | Qué hace |
|---|---|
| `/start` | Bienvenida + teclado con los lugares de la última publicación (de a dos por fila) y "Autoridades (resumen de la región)". |
| `/start <id>` | Deep link del botón de la web (`t.me/<bot>?start=huaraz`): suscribe directo, confirma y manda el boletín de hoy. Id desconocido → teclado. `/start autoridades` suscribe al boletín de autoridades. |
| botón del teclado (`lugar:<id>`) | Responde el callback ("Listo: Caraz"), guarda o cambia el lugar, confirma y manda el boletín. |
| `/hoy` | Boletín de hoy del lugar suscrito (con aviso si el pronóstico tiene 30 h o más); sin suscripción, el teclado. |
| `/lugar` | Muestra el lugar actual y el teclado para cambiarlo. |
| `/autoridad` | Boletín para municipalidades y defensa civil (`textos.autoridades`). |
| `/baja` | Borra la suscripción del chat. |
| `/ayuda` (`/help`) | Qué hace el bot y los comandos. |

Texto que no es comando: en chats privados responde con los comandos; en grupos se ignora. También acepta
`/comando@NombreDelBot`, `/autoridades` y `/stop` (= `/baja`).

## Cron diario (11:00 UTC = 06:00 en Perú)

`scheduled` deja el trabajo en `ctx.waitUntil`:

1. lee `meta`; si no hay publicación, o si `pronostico.generado_utc` tiene **30 h o más**, no envía nada (log);
2. si `envio:<fecha UTC>` ya está completo, no reenvía (los cron son "al menos una vez");
3. lista `SUBS` (`chat:*`, el lugar sale de la metadata) y a cada uno le manda `textos[lugar]` + un pie con `/baja`
   y `/lugar`; los que tienen un lugar sin boletín se omiten (log);
4. envía **en secuencia** con 50 ms entre mensajes; ante **429** espera `retry_after` (máx. 10 s) y reintenta una vez
   (máx. 5 reintentos por corrida); ante **403** (bloqueó el bot / lo sacaron del grupo) **borra la suscripción**;
   otros errores se cuentan y se loguean (`cron_envio_fallido`);
5. como mucho `MAX_ENVIOS_POR_CORRIDA` (var, 40 por defecto) mensajes por corrida, por el límite de 50 subrequests
   del plan gratis. El cursor queda en `envio:<fecha>`: si hay más suscriptores, agregar corridas el mismo día, p. ej.
   `"crons": ["0 11 * * *", "15 11 * * *", "30 11 * * *"]` (el plan gratis admite pocas; ver límites), y cada
   corrida sigue donde quedó. En el plan pagado se puede subir la variable (hasta 1 000).
6. log final `cron_resumen` con `enviados`, `fallidos`, `bajas`, `omitidos` y si quedan pendientes.

Probar en local: `npx wrangler dev --test-scheduled` y `curl "http://127.0.0.1:8787/__scheduled?cron=0+11+*+*+*"`
(con un `TELEGRAM_BOT_TOKEN` falso los envíos fallan y solo se loguean).

## Assets

- `assets.directory = ../app/web`; `html_handling` por defecto (`auto-trailing-slash`): `/autoridad` → redirección
  307 a `/autoridad/` (comprobado con `wrangler dev`); `not_found_handling` por defecto (`none`), sin modo
  single-page-application.
- `run_worker_first: ["/api/*", "/telegram/*"]`: el resto se sirve directo desde los assets sin invocar al Worker.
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
3. **Bot**: en Telegram, `@BotFather` → `/newbot` → guardar el token (nunca en git). Elegir el usuario del bot
   (p. ej. `NinaAlertaBot`).
4. **Secretos** (cada comando pide el valor sin mostrarlo):
   ```
   openssl rand -hex 32            # generar PUBLISH_TOKEN y, aparte, TELEGRAM_WEBHOOK_SECRET
   npx wrangler secret put PUBLISH_TOKEN
   npx wrangler secret put TELEGRAM_BOT_TOKEN
   npx wrangler secret put TELEGRAM_WEBHOOK_SECRET
   npx wrangler secret list
   ```
5. **Deploy**: `npm run check` y luego `npx wrangler deploy`. Anotar la URL
   (`https://nina-alerta.<subdominio>.workers.dev`). El cron puede tardar hasta 15 min en activarse.
6. **Webhook de Telegram** (con el mismo secreto del paso 4):
   ```
   export NINA_WORKER_URL=https://nina-alerta.<subdominio>.workers.dev
   read -s TELEGRAM_BOT_TOKEN; export TELEGRAM_BOT_TOKEN          # en fish: read -s -x TELEGRAM_BOT_TOKEN
   read -s TELEGRAM_WEBHOOK_SECRET; export TELEGRAM_WEBHOOK_SECRET
   node scripts/telegram-setup.mjs            # muestra lo que hará
   node scripts/telegram-setup.mjs --enviar   # setWebhook (url …/telegram/webhook + secret_token) y setMyCommands
   ```
   Equivale a `setWebhook` con `url=<NINA_WORKER_URL>/telegram/webhook`, `secret_token=<TELEGRAM_WEBHOOK_SECRET>`,
   `allowed_updates=["message","callback_query"]`; `getWebhookInfo` al final muestra el estado.
7. **Motor**: en `~/.config/nina-alerta/nina-alerta.env` (ver `app/engine/README.md`) poner
   `NINA_WORKER_URL=https://nina-alerta.<subdominio>.workers.dev` y `NINA_PUBLISH_TOKEN=<el mismo PUBLISH_TOKEN>`;
   probar con `.venv/bin/python -m app.engine publicar --dry-run` y luego `publicar`. Comprobar
   `curl -s $NINA_WORKER_URL/api/boletines | head -c 200`.
8. **Web**: en `app/web/js/config.js` poner `telegramBotUrl: "https://t.me/<usuario_del_bot>"` y volver a desplegar.
9. Ver logs: `npx wrangler tail` o Workers Logs en el panel (observabilidad activada, muestreo 100 %).

## Límites del plan gratis (Workers Free)

Valores de la referencia de Cloudflare incluida en `.skills/` (no consultados en vivo; confirmar en
<https://developers.cloudflare.com/workers/platform/limits/> y `/kv/platform/limits/`):

| Recurso | Límite gratis | Uso esperado |
|---|---|---|
| Invocaciones del Worker | 100 000 / día | solo `/api/*`, `/telegram/*` y el cron; los assets servidos directo no invocan al Worker |
| CPU por invocación | 10 ms | publicar ~100 KB de JSON está bien; un cuerpo cerca de 5 MB (`--campos`) podría pasarse |
| Subrequests por invocación | 50 | de ahí `MAX_ENVIOS_POR_CORRIDA = 40` |
| Cron triggers | pocos por cuenta (la referencia dice 3 por Worker) | 1 (11:00 UTC) |
| KV lecturas | 100 000 / día | 1–3 por pedido a la API o al bot |
| KV escrituras | 1 000 / día (1 por segundo por clave) | 3 por publicación (4/día), 1 por suscripción o cambio, 1 por corrida del cron |
| KV borrados / listados | 1 000 / día cada uno | `/baja`, 403 del cron / ~1 listado por corrida |
| KV tamaño de valor | 25 MiB | el Worker corta en 5 MB |
| KV consistencia | eventual, hasta ~60 s entre regiones | una publicación nueva puede tardar ~1 min en verse en todas partes |
| Assets | 20 000 archivos, 25 MiB por archivo | 29 archivos |

Telegram: ~30 mensajes/s en total y ~1 mensaje/s por chat; el cron manda ≤ 20/s.
