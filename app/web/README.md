# app/web · web de Nina Alerta

Sitio estático sin paso de build (HTML + CSS + módulos ES, fuentes del sistema). La única dependencia externa son
las teselas del mapa de autoridad (OpenStreetMap y, opcional, OpenTopoMap), con su atribución visible. Lo sirve el
Worker de Cloudflare como *static assets*; el Worker además responde la API. Diseño: `docs/design-spec/`
(01 = productor, artboard elegido; 03 = autoridad).

```
index.html             vista del productor (móvil primero, una columna)     → js/productor.js + js/ubicacion.js
baja/index.html        dejar de recibir SMS (/baja/, enlace de cada SMS)   → js/baja.js
autoridad/index.html   vista de autoridad (/autoridad/, escritorio y móvil) → js/autoridad.js + js/mapa.js (Leaflet)
vendor/leaflet/        Leaflet 1.9.4 (dist de npm, licencia BSD-2 en vendor/leaflet/LICENSE)
css/base.css           tokens del diseño, niveles, franjas, botones, foco
css/productor.css · css/autoridad.css
js/config.js           rutas de la API y del respaldo
js/datos.js            carga con respaldo + decodificación zlib+base64 (DecompressionStream "deflate")
js/niveles.js          niveles 0–3 (colores, nombres), peligros y acciones (= app/engine/config.py)
js/ubicacion.js        lógica pura: celda de 3 km y lugar más cercano, tramos hoy/noche/mañana, tarjetas, teléfono
js/resumen.js          lógica pura: peor aviso, titulares, ventana de quema, resumen de franjas, ranking
js/tiempo.js           horas locales de Perú leídas como texto (no depende de la zona del navegador)
js/ui.js               nodos compartidos (puntos de nivel, franja de 72 h, eje de días, aviso de datos)
img/                   ilustración 4 tintas, grano de papel 96 px, ícono
data/                  último pronóstico publicado (07/12/2026, de /api/pronostico y /api/boletines): respaldo sin conexión
tests/fixtures/        muestra fija del 28/11/2026 para las pruebas
tests/                 node --test app/web/tests/*.test.js
```

## Datos

1. `GET /api/pronostico` (esquema `pronostico-3km` v1, `app/engine/README.md`); si falla o no valida →
   `/data/pronostico.json`. La página dice "Vista previa con datos guardados" cuando usa el respaldo y avisa si el
   pronóstico tiene más de 9 h (`CONFIG.horasDesactualizado`).
2. `GET /api/boletines` (`{"emitido_local", "textos": {id: texto}}`) → `/data/boletines.json`. La vista de autoridad
   muestra `textos.autoridades`.
3. El productor usa `lugares[]` (lugar elegido de la lista) o, con "Usar mi ubicación", decodifica las 4
   `niveles_grilla` y lee la celda de 3 km de su posición (fila/columna más cercana en `grilla.lat`/`grilla.lon`;
   fuera de la grilla → mensaje "fuera de cobertura" y la lista). La autoridad decodifica en el navegador
   `peligros.<id>.niveles_grilla` (72 × 70 × 35, uint8) y la pinta como una imagen de 35 × 70 píxeles
   (`L.imageOverlay`, sin suavizado) sobre OpenStreetMap; el selector de peligro y el deslizador de hora solo
   vuelven a pintar esa imagen. Fila 0 = sur (se dibuja abajo), columna 0 = oeste. Sin `DecompressionStream` el mapa muestra un aviso y la
   tabla de lugares (equivalente accesible del mapa) sigue funcionando.
4. Lugar elegido: `?lugar=<id>` > ubicación guardada (`localStorage["nina-alerta:ubicacion"]`) >
   `localStorage["nina-alerta:lugar"]`; sin nada, la página pregunta "¿Dónde estás?".
5. Sin conexión: el productor guarda el último pronóstico en `localStorage["nina-alerta:pronostico"]` y lo usa
   (con el aviso de datos guardados) si la API y el respaldo fallan.

## Vista del productor

"¿Dónde estás?" → botón grande "Usar mi ubicación" (Geolocation, solo en HTTPS; la posición no sale del teléfono
salvo que se suscriba por SMS con ella) o búsqueda en la lista de lugares. Luego "Cómo te va a ir": hoy, esta noche
y mañana, una tarjeta por peligro con color + icono + palabra (nunca solo color) + una acción, de mayor a menor
riesgo; "¿Puedo quemar rastrojo?" del lugar con nombre más cercano; y el alta de SMS (celular, casilla de
consentimiento, `POST /api/suscribir`) con el enlace a `/baja/`.

## Probar en local

```
cd cloudflare && npx wrangler dev               # http://127.0.0.1:8787/ (web + API + SMS simulados)
cd app/web && python3 -m http.server 8000     # solo la web: http://127.0.0.1:8000/ y /autoridad/
node --test app/web/tests/*.test.js            # desde la raíz del repo
```

Sin la API, la web cae al respaldo de `data/`. Para ver un pronóstico nuevo: copiar `salidas/pronostico.json` y
`salidas/boletines.json` a `app/web/data/`.

## Lo que necesita el Worker

- Servir `app/web/` como assets; `/autoridad` → `/autoridad/` (`html_handling` por defecto, auto-trailing-slash).
  No usar `not_found_handling: "single-page-application"`.
- `GET /api/pronostico` y `GET /api/boletines`: `200`, `Content-Type: application/json; charset=utf-8`, mismo
  origen (no hace falta CORS), `Cache-Control` corto (p. ej. `public, max-age=300`). En error, un `5xx`/`404` y la
  web usa el respaldo.
- Opcional: excluir `tests/` y `README.md` de los assets (`.assetsignore`).
