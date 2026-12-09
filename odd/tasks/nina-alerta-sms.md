# Nina Alerta v2 · SMS alerts, "where am I" view, OpenStreetMap authority map

Finish the hackathon product before 2026-12-08 23:59 Lima: drop Telegram, add SMS alerts (textbee, simulated until the key exists), a simple location-first producer view and a real OpenStreetMap map for authorities, optimized for web and mobile.
Branch: `feat/nina-alerta-sms`. Model work continues in `odd/tasks/model-iteration.md`.

## Specs

- S1: "dale auditalo dime qué falta para quedar terminado completo sácale el Telegram dale avisos x SMS creo que desde github hay Repos que mande los avisos x SMS que sea funcional investiga como hacer una interfaz que de verdad comunique intuitiva sin tanto lío visual muchos ni sabes ubicarse en el mapa creo que sería cuestión de poner un donde me encuentro y según eso decirles como les va a ir y para el estado si un mapa pero un openstret map osea un mapa de verdad xq ese no es tan visible nc que más"
- S2: "hay un repo de github que lo hace gratis revisa" → research: no free repo sends SMS to Peru without a phone + SIM; chosen route textbee (textbee/textbee, Android app + hosted API, free 50/day, 300/month), `POST https://api.textbee.dev/api/v1/gateway/devices/{deviceId}/send-sms` with header `x-api-key`; simulated sender until the user provides the API key and device id.
- S3: "ya dale termina el resto optimizado para web y móvil lo que te dije"
- S5: "SMSgate creo que va a ser primero deja el simulado por mientras continúa con la app auditala déjala todo ok con playwright que no tenga fallos que sea intuitiva y todo"
- S4: the user cannot open/sign up to textbee → SMS must also work with Twilio (no phone needed) and SMSGate (capcom6/android-sms-gateway, free cloud, Android phone + SIM).

## Tasks

| ID | Specs | Task | Route | Commit |
|---|---|---|---|---|
| N1 | S1 | Remove Telegram everywhere (Worker code, routes, secrets config, tests, web button/tab, engine docs/tests, README/report) | delegated writer (5+ files) | 3629748 |
| N2 | S1,S2 | SMS subscription and sending: POST /api/suscribir (phone +51 9XXXXXXXX, place or lat/lon, explicit consent, timestamp), POST /api/baja, KV `sms:<phone>`; textbee sender behind an interface with a simulated provider when secrets are absent; cron sends ≤ 160-300-char SMS bulletins per subscriber's place/cell; tests | delegated writer | dbb6587 |
| N3 | S1,S3 | Producer view: "Usar mi ubicación" (Geolocation with reason text) → nearest grid cell, fallback place list with search, out-of-coverage message; one card per hazard with color + icon + word + one action; large text, single column, mobile first; SMS sign-up form | delegated writer | 7436b8d |
| N4 | S1,S3 | Authority view: Leaflet (vendored in app/web/vendor) + OpenStreetMap tiles with attribution, 3 km hazard grid overlay, hour slider, places, ranking; responsive | delegated writer | c7bce32 |
| N5 | S1 | Docs: REPORTE_PRODUCTO.md and README updated to what ships (4 hazards, SMS, live URL), refreshed backup JSON, deploy | delegated writer + parent deploy | 8bcf27b (deploy pending, parent) |
| N6 | S1 | Docs accuracy: REPORTE_PRODUCTO.md section 1 and table describe both the final Kaggle pair C29u / C29um2 (public 0.51510 / 0.51575, from odd/tasks/model-iteration.md L140-L153, T90-T93) and the live engine (0.60 ens20 + 0.40 GLtau30 + 00 UTC model, app/engine/config.py); report section 5 step 2 fixed; Telegram mentions in docs/CURSO_INTENSIVO.md and docs/INVESTIGACION.md replaced by SMS (textbee); team names not found in the repo, placeholder kept | delegated writer | ac00613 |
| N7 | S4 | Provider-selectable SMS sender (`crearEnviador` factory in cloudflare/src/sms.ts, same `EnviadorSms` interface for cron/suscripción): Twilio > SMSGate > textbee > simulated, chosen by which secrets exist; tests for selection and Twilio/SMSGate request shape (RED 8 failing → GREEN 88/88, `npm run check` green); docs (README, REPORTE_PRODUCTO, CURSO_INTENSIVO, INVESTIGACION) updated; deployed version fc409571-f940-4b38-9b57-17c4acf3b2b9 (/ and /api/pronostico 200, /api/suscribir without consent 400). cloudflare/README.md and wrangler.jsonc comments still describe textbee only (outside N7 edit surface) | inline (parent agent) | db57a80 |
| N8 | S5 | SMS provider order SMSGate > Twilio > textbee > simulated in `crearEnviador` (cloudflare/src/sms.ts); simulated stays active (no secrets set). Test-first: selection table in cloudflare/test/sms.test.mjs (RED 2 failing → GREEN 91/91, `npm run check` green); order updated in cloudflare/README.md, wrangler.jsonc, cron.ts comment, README.md, REPORTE_PRODUCTO.md, CURSO_INTENSIVO.md, INVESTIGACION.md and the N7 activation section | inline (worker) | 8eda815 |
| N9 | S5 | Playwright audit (390×844 and 1440×900; local static server with /api proxied to live, then live): first load, geolocation inside/outside/denied, search + remember + change place, SMS validation and simulated success with +51900000000 then /baja/, authority map (tiles, hazard, slider, popup, ranking, bulletin, detail), keyboard, tap targets, overflow, contrast, console/network errors, API-down and loading states. Fixes: visible "Cargando el pronóstico…" state; SMS form hidden until a place is chosen (one primary action); "Cambiar lugar" and out-of-coverage no longer focus the search box (phone keyboard hid the options/message); 44 px tap targets (header link, Autoridad/Productor toggle, ranking names, hour slider, map zoom). Regression tests app/web/tests/interfaz.test.js (RED 3 → GREEN 30/30). Deployed 69ab90a7-bfe2-477e-aaee-3edf8e311ced; live audit 0 findings at both sizes. Screenshots: /tmp/claude-1000/s/097033559295/scratchpad/audit/{before,after,live}/ | inline (worker) | c0d6593 |

## Log

- L1 (user): S1. Audit findings: live site OK; Telegram never configured; no geolocation; canvas map without basemap; grid covers only the Callejón de Huaylas/Conchucos strip; report and README stale; model upgrade to C29u not worth it in the time left.
- L2 (user): S2 → textbee recommended (free with an Android phone + Peruvian SIM).
- L3 (user): S3, implementation authorized.

## N7 · How to activate real SMS

Set the secrets of ONE provider (the first complete one wins: SMSGate > Twilio > textbee > simulated, since N8); no redeploy needed. Run from `cloudflare/`.

SMSGate (free; install the SMS Gateway for Android app, enable "Cloud server", copy its username/password):

```bash
CLOUDFLARE_ACCOUNT_ID=7f76e45b57067d4bfc128d1049a20607 npx wrangler secret put SMSGATE_USER
CLOUDFLARE_ACCOUNT_ID=7f76e45b57067d4bfc128d1049a20607 npx wrangler secret put SMSGATE_PASSWORD
# optional, only for a private server (default https://api.sms-gate.app/3rdparty/v1):
CLOUDFLARE_ACCOUNT_ID=7f76e45b57067d4bfc128d1049a20607 npx wrangler secret put SMSGATE_URL
```

Twilio (no phone; trial credit only sends to numbers verified in the Twilio console):

```bash
CLOUDFLARE_ACCOUNT_ID=7f76e45b57067d4bfc128d1049a20607 npx wrangler secret put TWILIO_ACCOUNT_SID
CLOUDFLARE_ACCOUNT_ID=7f76e45b57067d4bfc128d1049a20607 npx wrangler secret put TWILIO_AUTH_TOKEN
CLOUDFLARE_ACCOUNT_ID=7f76e45b57067d4bfc128d1049a20607 npx wrangler secret put TWILIO_FROM            # Twilio number, e.g. +1XXXXXXXXXX
# or, instead of TWILIO_FROM:
CLOUDFLARE_ACCOUNT_ID=7f76e45b57067d4bfc128d1049a20607 npx wrangler secret put TWILIO_MESSAGING_SERVICE_SID
```

textbee (alternative): `TEXTBEE_API_KEY` and optional `TEXTBEE_DEVICE_ID`, same command.

Check: subscribe on the web; the response field `proveedor` says `twilio`, `smsgate`, `textbee` or `simulado`. API refs: Twilio https://www.twilio.com/docs/messaging/api/message-resource, SMSGate https://docs.sms-gate.app/features/sending-messages/ (POST {base}/messages, Basic auth, `{textMessage:{text}, phoneNumbers:[...]}`).
