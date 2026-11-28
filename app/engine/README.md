# app/engine · motor de pronóstico de Nina Alerta

Baja el GFS más reciente, lo pasa por **nuestro modelo de la competencia** y entrega, para las próximas 72 h y cada
celda de 3 km, los niveles de cuatro peligros, más un resumen por lugar y un boletín corto en español para el bot
(los boletines empiezan con el título `config.TITULO` = "Nina Alerta"). Luego `publicar` envía el resultado al
Worker de Cloudflare, que sirve la web y el bot (el motor, con PyTorch, corre en esta PC; ver L72).

```
GFS Open-Meteo (app/gfs_forecast.py, caché 3 h) → U-Nets + GLtau30 + modelo de 00 UTC → RH, T, U, V a 3 km por hora
  → niveles 0–3 por celda y hora → lugares (horario, peor nivel del día, ventana de quema) → JSON web + boletines
  → publicar: POST <worker>/api/publicar
```

## Cómo correrlo

Desde la raíz del repositorio, con `.venv` (numpy, scipy, pandas, torch, requests). Necesita `data/static.npz` y,
en `models/`, los 20 `.pt`, `manifest.json`, `norm_stats.npz`, `h00_full.npz` y `gltau30_full_coef.npz`
(`fbn3_full_coef.npz` si se elige FBn3; todos fuera de git, ver `models/README.md`). La data de entrenamiento solo
hace falta para `construir-*`, `verificar*` y `brecha`.

```
.venv/bin/python -m app.engine pronostico                    # GFS en vivo → salidas/
.venv/bin/python -m app.engine pronostico --miembros 5       # más rápido: las 5 primeras U-Nets
.venv/bin/python -m app.engine pronostico --entrada-npz data/test.npz --desde 2024070500   # offline, sin red
.venv/bin/python -m app.engine pronostico --campos           # agrega T, HR, U, V por hora al JSON (~1 MB más)
.venv/bin/python -m app.engine construir-gltau30             # models/gltau30_full_coef.npz desde la data oficial (36 s)
.venv/bin/python -m app.engine construir-fbn3                # models/fbn3_full_coef.npz desde la data oficial (3 min)
.venv/bin/python -m app.engine verificar --horas 168         # reproduce las predicciones de test guardadas
.venv/bin/python -m app.engine verificar-gltau30             # GLtau30 guardado vs train/exp/t29 → verificacion_gltau30.json
.venv/bin/python -m app.engine brecha                        # brecha contra C15a en V1/VM → brecha_c15a.json
.venv/bin/python -m app.engine publicar --dry-run            # valida salidas/ y muestra el tamaño, sin enviar
.venv/bin/python -m app.engine publicar --url https://<worker>   # POST a <worker>/api/publicar (token en el entorno)
.venv/bin/python -m pytest -q app/engine/tests               # tests (o, sin pytest: python -m app.engine.tests)
```

La ridge del producto se elige en `config.RIDGE` (variable de entorno `BH_RIDGE`): `GLtau30` (por defecto) o `FBn3`.

**Open-Meteo.** La grilla completa cuenta ~221 llamadas. El motor descarga como mucho una vez cada 3 h
(`CACHE_MAX_EDAD_H`; ≤ 8 descargas/día ≈ 1 800 llamadas, bajo el límite de 10 000/día) y el resto del tiempo lee
`salidas/cache/`. Pide 4 h pasadas y 72 + 4 + 3 h futuras: un miembro usa lags de ±4 h y la caché puede tener 3 h.
Si un usuario pide el pronóstico, la web debe leer `salidas/pronostico.json`, nunca correr una descarga.
El GFS en vivo es solo para el producto; el modelo se entrenó solo con la data oficial.

## Salidas (`salidas/`, fuera de git)

| Archivo | Contenido |
|---|---|
| `pronostico.json` | JSON para la web (esquema abajo), ~85–135 KB sin `--campos` |
| `boletines/<lugar>.txt` | Boletín del productor por lugar, texto plano, ~500–1 000 caracteres (el test exige < 4 096, límite de Telegram) |
| `boletines/autoridades.txt` | Boletín para municipalidades y defensa civil |
| `boletines.json` | `{"emitido_local", "textos": {id: texto}}`, para el bot |
| `corrida.json` | Tiempos, memoria pico, miembros usados y fuente del GFS |
| `cache/gfs_cache.npz` + `.json` | Última descarga del GFS y cuándo se hizo |

### Esquema de `pronostico.json` (`esquema: "pronostico-3km"`, `version: 1`)

- `generado_utc`, `fuente` (proveedor, hora de descarga, rango del GFS, si vino de caché) y `modelo` (`descripcion`,
  `ridge` "GLtau30" o "FBn3", `pesos` p. ej. `{"unet": 0.6, "gltau30": 0.4}`, `alpha00`, `miembros_unet` y
  `brecha_c15a` = el `resumen` de `brecha_c15a.json` si se midió para esa ridge).
- `grilla`: `filas` 70, `columnas` 35, `fila0` "sur", `columna0` "oeste", `lat` (70), `lon` (35), `elevacion_m`.
- `horas_utc` (`YYYYMMDDHH`) y `horas_local` (ISO 8601 con `-05:00`), las dos de largo H = 72.
- `niveles`: `{"0": "Sin aviso", "1": "Moderado", "2": "Alto", "3": "Extremo"}`.
- `peligros.<helada|incendio|viento|aire_seco>`: `nombre`, `umbrales` (texto), `fuente` por nivel,
  `niveles_grilla` (arreglo H × 70 × 35) y `max_nivel_por_hora` (H).
- `lugares[]`: `id`, `nombre`, `lat`, `lon`, `fila`, `columna`, `lat_pixel`, `lon_pixel`, `elevacion_m` (del píxel),
  `horario` (`T_C`, `HR`, `viento_ms`, `viento_dir_deg` de donde viene el viento, `niveles.<peligro>`, todos de largo H)
  y `dias[]` (`fecha` local, `horas`, `peor.<peligro>` = {`nivel`, `hora_local` del primer peor nivel, `valor`
  extremo del día, `campo`, `hora_valor`}, `ventana_quema` [[inicio, fin)], `horas_quema`, `horas_de_dia`).
- `resumen_grilla.<peligro>.<fecha>`: % de celdas con peor nivel del día ≥ 1, ≥ 2 y 3.
- `ventana_quema_grilla`: arreglo 70 × 35, 1 si la celda tiene al menos una hora segura para quemar en las 72 h.
- `campos` (solo con `--campos`): `T_C`, `HR` (escala 0.1) y `U`, `V` (escala 0.01), H × 70 × 35.

Cada arreglo es `{"codificacion": "zlib+base64", "dtype": "uint8" | "int16", "forma": [...], ["escala"], "datos"}`:
base64 de los bytes en orden C comprimidos con zlib; valor = dato × `escala` si existe. En JavaScript:
`pako.inflate(Uint8Array.from(atob(datos), c => c.charCodeAt(0)))` y luego `new Uint8Array(...)` o
`new Int16Array(buf.buffer)` (little-endian). `outputs.decode_array` y `outputs.validate` son la referencia.

## Umbrales (una sola tabla: `config.PELIGROS`)

T_C = temperatura a 2 m (°C), HR = humedad relativa a 2 m (%), VIENTO = √(U² + V²) a 10 m (m/s, media horaria, no
ráfaga). El nivel de cada celda y hora es el más alto que se cumple. Los marcados *provisional* hay que calibrarlos con
SENAMHI y con la gente de la zona; las citas marcadas "verificar" vienen de memoria y falta confirmar la referencia.

| Peligro | Umbrales (texto exacto del JSON) | Fuente |
|---|---|---|
| Helada (`helada`) | nivel 1: T_C <= 2; nivel 2: T_C <= 0; nivel 3: T_C <= -3 | 1: provisional (helada agronómica: la planta se enfría más que el aire); 2: SENAMHI, helada meteorológica = aire ≤ 0 °C (Atlas de heladas del Perú; verificar cita); 3: provisional (daño fuerte en papa y maíz) |
| Incendio / quema de rastrojo (`incendio`) | nivel 1: HR < 40 y VIENTO >= 3 o HR < 30; nivel 2: HR < 30 y VIENTO >= 6; nivel 3: HR < 30 y VIENTO >= 8.3 | 1: provisional; 2: provisional (umbral pedido: HR < 30 % y viento > 6 m/s); 3: regla 30-30-30 del manejo del fuego (HR < 30 %, viento > 30 km/h), sin la condición T > 30 °C, que en la sierra casi nunca se da |
| Viento fuerte (`viento`) | nivel 1: VIENTO >= 8; nivel 2: VIENTO >= 10.8; nivel 3: VIENTO >= 13.9 | Escala de Beaufort (OMM): fuerza 5, 6 y 7 |
| Aire muy seco (`aire_seco`) | nivel 1: HR < 40; nivel 2: HR < 30; nivel 3: HR < 20 | 1 y 3: provisional; 2: regla 30-30-30 |

**Ventana de quema** (provisional, `config.VENTANA_QUEMA`): horas de 07:00 a 16:59 (hora local) sin aviso de incendio
ni de viento, con viento < 4 m/s y HR ≥ 40 %, en tramos de al menos 2 h seguidas. Se informa como [inicio, fin).

El peor nivel del día usa el día local (UTC−5). El boletín muestra el valor extremo del día y su hora; la HR se
redondea hacia abajo para que "HR < 30 %" nunca se lea "30 %".

## Modelo que usa el producto y su brecha con C15a

C15a (Kaggle público **0.51077**) = 0.60 · ens20 + 0.40 · zoo8 + modelo de 00 UTC. El zoo8 completo lleva 7 ridges
"por hora" que solo tienen coeficientes para las 8 horas evaluadas (00, 03, …, 21 UTC) y pesarían ~424 MB, así que el
producto usa **una** de sus ridges que sirve a todas las horas: **GLtau30** (`train/exp/t29/zoo.py`, `ZOO["GLtau30"]`):
los píxeles que comparten la celda GFS más cercana comparten un modelo (40 grupos), con las 4 variables del GFS en
las 3 × 3 celdas vecinas y lags de −2 a +2 h más 3 armónicos de la hora, un **solo ajuste para todas las horas**
(pendientes globales), peso exp(−edad / 30 días) y λ = 0.03. Sus coeficientes ocupan 7 MB
(`models/gltau30_full_coef.npz`: `W` 2450 × 186 × 4 float32, `b`, y `mu`/`sd` por grupo) y se reajustan de forma
determinista con la data oficial (`construir-gltau30`, 36 s, 0.5 GB). Como tiene armónicos de la hora, predice
también las 16 horas no evaluadas.

- **producto = 0.60 · promedio de las U-Nets + 0.40 · GLtau30**, HR recortada a [0, 100];
- a las 00 UTC: α · modelo de 00 UTC + (1 − α) · mezcla, con los α de C15a (RH 0.56, T 0.97, U 0.97, V 0.96);
- alternativa elegible (`BH_RIDGE=FBn3`): la misma mezcla con FBn3, la ridge por píxel del motor T33.

Brecha medida con la métrica oficial en las horas evaluadas, con los mismos miembros de validación que
`train/exp/t29/t29_eval.py`; GLtau30 se reajusta en cada fold con el código del motor (nada ajustado en las
validaciones; `brecha_c15a.json`):

| | V1 (junio) | VM (mayo) |
|---|---|---|
| Análogo de C15a (0.60 ens + 0.40 zoo8 + 00 UTC) | 0.49308 | 0.44189 |
| **Producto** (0.60 ens + 0.40 GLtau30 + 00 UTC) | **0.48797** | **0.44220** |
| Brecha producto − C15a | **−0.0051** | **+0.0003** |
| Días en que el producto es peor que C15a | 25 / 29 | 15 / 30 |
| Alternativa FBn3 (0.60 ens + 0.40 FBn3 + 00 UTC, motor T33) | 0.48426 (−0.0088) | 0.43613 (−0.0058) |
| Sensibilidad 0.80 / 0.20 GLtau30 | 0.48527 | 0.43293 |
| Sensibilidad 0.70 / 0.30 GLtau30 | 0.48751 | 0.43829 |
| Sensibilidad 0.50 / 0.50 GLtau30 | 0.48666 | 0.44463 |
| Solo U-Nets + 00 UTC | 0.47558 | 0.41806 |

GLtau30 recorta la brecha de FBn3 (−0.0088 / −0.0058) a −0.0051 / +0.0003: en mayo el producto queda a la par de
C15a y en junio entre C13h (0.48312, Kaggle 0.50251) y C15a. Los puntajes coinciden con la medición de T33 sobre los
archivos float16 de t29 (0.48792 / 0.44215) salvo +0.00005 por el redondeo a float16. Fuera de las horas evaluadas no
hay referencia de C15a; el producto en todas las horas da 0.47318 / 0.41967 (con FBn3, 0.46914 / 0.41375; no es la
métrica oficial).

**Verificación** (`verificar --horas 168`): sobre el GFS de test de la competencia, las 20 U-Nets del motor reproducen
las predicciones de test guardadas en el entrenamiento con diferencia máxima RH 0.055, T 0.128, U 0.018, V 0.010
(paso de float16 de los archivos guardados más ruido CPU vs GPU); FBn3 coincide en el 99.7 % de los valores tras
redondear a float16 (máx. T 0.125 = medio paso); el modelo de 00 UTC es idéntico (0.0).

**GLtau30 desde coeficientes guardados** (`verificar-gltau30` → `verificacion_gltau30.json`): con coeficientes de
cada fold guardados en un npz y vueltos a leer por `predict_gltau30`, el motor reproduce
`train/exp/out/t29/m_GLtau30_<fold>.npy` (float16) en las horas evaluadas en el **99.988 %** (V1) y **99.989 %** (VM)
de los valores tras redondear a float16; las diferencias son de un paso de float16 en empates de redondeo (máx. RH
0.0625, T 0, U/V 0.004). Con `models/gltau30_full_coef.npz` sobre el test, frente a un reajuste nuevo de `zoo.member`:
diferencia máxima RH 7.6e-6, T 3.1e-5, U 1.0e-6, V 1.9e-6 (99.989 % iguales en float16); un reajuste nuevo da
coeficientes idénticos bit a bit al archivo guardado. En las horas no evaluadas las predicciones son finitas y la HR
está en [0, 100].

**Cómo se arma.** La clase `UNet` se ejecuta desde `train/exp/unet.py` (no se copia) y la entrada replica
`make_batch` para las opciones que usan los 20 miembros, con la normalización de `models/norm_stats.npz`; GLtau30
replica `zoo.member` (`fit_gltau30` usa `zoo.Context` y las mismas expresiones; un test lo compara con `zoo.member`);
FBn3 usa las mismas variables que `train/exp/fam2/fam_b.py`; el modelo de 00 UTC es `train/exp/t25/h00.py`; la mezcla
es `bh_repro.assemble` extendida a todas las horas (un test lo comprueba).

## Publicación en el Worker (`publicar`)

`python -m app.engine publicar [--url URL] [--salida salidas/] [--dry-run] [--timeout 30] [--reintentos 2] [--espera 5]`

- Lee `salidas/pronostico.json` (validado con `outputs.validate`, esquema `pronostico-3km` v1) y
  `salidas/boletines.json` (`emitido_local` y `textos` no vacíos).
- Envía `POST <URL>/api/publicar` con cuerpo JSON `{"pronostico": {...}, "boletines": {...}, "generado":
  "2026-11-28T23:15:04Z"}` (`generado` = hora UTC del envío, ISO 8601) y cabeceras
  `Authorization: Bearer $NINA_PUBLISH_TOKEN`, `Content-Type: application/json; charset=utf-8`.
- La URL sale de `--url` o de `NINA_WORKER_URL`; exige `https` salvo `localhost` / `127.0.0.1`. El token solo se lee
  del entorno y nunca se imprime. Máximo 5 MB de cuerpo (el Worker responde 413 desde 5 000 000 bytes); sin `--campos` pesa
  ~100 KB.
- 2xx: imprime `{"estado", "intentos", "bytes", "endpoint", "respuesta"}` y sale con 0. 401/403: error inmediato
  ("revisa NINA_PUBLISH_TOKEN"); otros 4xx (p. ej. 400): error inmediato con la respuesta del Worker; 5xx, 429, error
  de red o tiempo agotado (30 s por intento): 2 reintentos con esperas de 5 s y 10 s. Todo error sale con código 1 y
  `error: ...` en stderr.
- `--dry-run` valida, mide y muestra `bytes`, `horas`, `lugares`, `boletines` y si hay token, sin red.

Los tests (`tests/test_publicar.py`) lo prueban contra un servidor HTTP local (stdlib, 127.0.0.1) con 200, 401, 400,
5xx repetidos, 5xx que se recupera y tiempo agotado.

## Corrida automática (systemd, plantilla en `deploy/`)

`deploy/nina-alerta.service` corre `pronostico` y, si sale bien, `publicar`, con el `.venv` del repositorio,
`Nice=10`, `CPUQuota=200%`, `MemoryHigh=2500M`, `MemoryMax=3G` y 40 min de tope. `deploy/nina-alerta.timer` lo dispara
a las **05:15, 11:15, 17:15 y 23:15 UTC** (~5 h después de los ciclos 00/06/12/18 del GFS; `Persistent=true`, hasta
2 min de retraso aleatorio). **No está instalado ni habilitado**: instalarlo y crear el token necesita el OK del
usuario. Para instalarlo (usuario normal, sin sudo):

```
mkdir -p ~/.config/systemd/user ~/.config/nina-alerta
cp app/engine/deploy/nina-alerta.service app/engine/deploy/nina-alerta.timer ~/.config/systemd/user/
cp app/engine/deploy/nina-alerta.env.example ~/.config/nina-alerta/nina-alerta.env
chmod 600 ~/.config/nina-alerta/nina-alerta.env      # y poner el token real y la URL del Worker
# si el repositorio no está en ~/become-human-hackathon-ia-pucp, editar WorkingDirectory y ExecStart del .service
systemd-analyze --user verify ~/.config/systemd/user/nina-alerta.service
systemctl --user daemon-reload
systemctl --user start nina-alerta.service           # una corrida de prueba ahora
journalctl --user -u nina-alerta.service -n 50       # ver el resultado
systemctl --user enable --now nina-alerta.timer      # activar las 4 corridas diarias
systemctl --user list-timers nina-alerta.timer
loginctl enable-linger "$USER"                       # para que corra aunque no haya sesión abierta
```

Para quitarlo: `systemctl --user disable --now nina-alerta.timer`. Si una corrida falla, el Worker conserva la última
publicación buena; el journal guarda el `error: ...` de `publicar`.

## Tiempo y memoria (CPU de 4 núcleos, 2 hilos, sin GPU)

Corrida real del 28/11/2026 22:27 UTC con GFS en vivo y GLtau30 (T36): descarga 3 s (83 h; Open-Meteo respondió
rápido), modelo 153 s (20 U-Nets 151 s, GLtau30 1.3 s, 00 UTC y mezcla 1 s), 2 min 40 s en total, memoria pico
0.65 GB, `pronostico.json` 84 KB; `publicar --dry-run`: cuerpo de 92.7 KB (72 h, 17 lugares, 18 boletines).
Corrida del 28/11/2026 19:00 UTC (T33, FBn3): descarga 96 s, modelo 98 s, 0.65 GB; desde la caché, 1 min 28 s en
total. Con `--miembros 2` el modelo tarda ~10 s. `construir-gltau30`: 36 s y 0.5 GB; `verificar-gltau30`: 80 s y
1.1 GB; `brecha`: 58 s y 0.8 GB.
