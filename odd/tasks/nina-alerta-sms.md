# Nina Alerta v2 · SMS alerts, "where am I" view, OpenStreetMap authority map

Finish the hackathon product before 2026-12-08 23:59 Lima: drop Telegram, add SMS alerts (textbee, simulated until the key exists), a simple location-first producer view and a real OpenStreetMap map for authorities, optimized for web and mobile.
Branch: `feat/nina-alerta-sms`. Model work continues in `odd/tasks/model-iteration.md`.

## Specs

- S1: "dale auditalo dime qué falta para quedar terminado completo sácale el Telegram dale avisos x SMS creo que desde github hay Repos que mande los avisos x SMS que sea funcional investiga como hacer una interfaz que de verdad comunique intuitiva sin tanto lío visual muchos ni sabes ubicarse en el mapa creo que sería cuestión de poner un donde me encuentro y según eso decirles como les va a ir y para el estado si un mapa pero un openstret map osea un mapa de verdad xq ese no es tan visible nc que más"
- S2: "hay un repo de github que lo hace gratis revisa" → research: no free repo sends SMS to Peru without a phone + SIM; chosen route textbee (textbee/textbee, Android app + hosted API, free 50/day, 300/month), `POST https://api.textbee.dev/api/v1/gateway/devices/{deviceId}/send-sms` with header `x-api-key`; simulated sender until the user provides the API key and device id.
- S3: "ya dale termina el resto optimizado para web y móvil lo que te dije"

## Tasks

| ID | Specs | Task | Route | Commit |
|---|---|---|---|---|
| N1 | S1 | Remove Telegram everywhere (Worker code, routes, secrets config, tests, web button/tab, engine docs/tests, README/report) | delegated writer (5+ files) | 3629748 |
| N2 | S1,S2 | SMS subscription and sending: POST /api/suscribir (phone +51 9XXXXXXXX, place or lat/lon, explicit consent, timestamp), POST /api/baja, KV `sms:<phone>`; textbee sender behind an interface with a simulated provider when secrets are absent; cron sends ≤ 160-300-char SMS bulletins per subscriber's place/cell; tests | delegated writer | dbb6587 |
| N3 | S1,S3 | Producer view: "Usar mi ubicación" (Geolocation with reason text) → nearest grid cell, fallback place list with search, out-of-coverage message; one card per hazard with color + icon + word + one action; large text, single column, mobile first; SMS sign-up form | delegated writer | 7436b8d |
| N4 | S1,S3 | Authority view: Leaflet (vendored in app/web/vendor) + OpenStreetMap tiles with attribution, 3 km hazard grid overlay, hour slider, places, ranking; responsive | delegated writer | c7bce32 |
| N5 | S1 | Docs: REPORTE_PRODUCTO.md and README updated to what ships (4 hazards, SMS, live URL), refreshed backup JSON, deploy | delegated writer + parent deploy | 8bcf27b (deploy pending, parent) |
| N6 | S1 | Docs accuracy: REPORTE_PRODUCTO.md section 1 and table describe both the final Kaggle pair C29u / C29um2 (public 0.51510 / 0.51575, from odd/tasks/model-iteration.md L140-L153, T90-T93) and the live engine (0.60 ens20 + 0.40 GLtau30 + 00 UTC model, app/engine/config.py); report section 5 step 2 fixed; Telegram mentions in docs/CURSO_INTENSIVO.md and docs/INVESTIGACION.md replaced by SMS (textbee); team names not found in the repo, placeholder kept | delegated writer | ac00613 |

## Log

- L1 (user): S1. Audit findings: live site OK; Telegram never configured; no geolocation; canvas map without basemap; grid covers only the Callejón de Huaylas/Conchucos strip; report and README stale; model upgrade to C29u not worth it in the time left.
- L2 (user): S2 → textbee recommended (free with an Android phone + Peruvian SIM).
- L3 (user): S3, implementation authorized.
