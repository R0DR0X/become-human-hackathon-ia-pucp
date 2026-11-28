# app/engine · motor de pronóstico del producto

Baja el GFS más reciente, lo pasa por **nuestro modelo de la competencia** y entrega, para las próximas 72 h y cada
celda de 3 km, los niveles de cuatro peligros, más un resumen por lugar y un boletín corto en español para el bot.
No depende del estilo visual, del nombre ni del hosting (aún sin decidir).

```
GFS Open-Meteo (app/gfs_forecast.py, caché 3 h) → U-Nets + FBn3 + modelo de 00 UTC → RH, T, U, V a 3 km por hora
  → niveles 0–3 por celda y hora → lugares (horario, peor nivel del día, ventana de quema) → JSON web + boletines
```

## Cómo correrlo

Desde la raíz del repositorio, con `.venv` (numpy, scipy, pandas, torch, requests). Necesita `data/static.npz` y,
en `models/`, los 20 `.pt`, `manifest.json`, `norm_stats.npz`, `h00_full.npz` y `fbn3_full_coef.npz` (todos fuera de
git; ver `models/README.md`). La data de entrenamiento solo hace falta para `construir-fbn3` y `brecha`.

```
.venv/bin/python -m app.engine pronostico                    # GFS en vivo → salidas/
.venv/bin/python -m app.engine pronostico --miembros 5       # más rápido: las 5 primeras U-Nets
.venv/bin/python -m app.engine pronostico --entrada-npz data/test.npz --desde 2024070500   # offline, sin red
.venv/bin/python -m app.engine pronostico --campos           # agrega T, HR, U, V por hora al JSON (~1 MB más)
.venv/bin/python -m app.engine construir-fbn3                # models/fbn3_full_coef.npz desde la data oficial (3 min)
.venv/bin/python -m app.engine verificar --horas 168         # reproduce las predicciones de test guardadas
.venv/bin/python -m app.engine brecha                        # brecha contra C15a en V1/VM → brecha_c15a.json
.venv/bin/python -m app.engine.tests                         # tests (o: python -m pytest app/engine/tests)
```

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

- `generado_utc`, `fuente` (proveedor, hora de descarga, rango del GFS, si vino de caché) y `modelo` (mezcla, pesos,
  α de 00 UTC, U-Nets usadas, `brecha_c15a`).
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

C15a (Kaggle público **0.51077**) = 0.60 · ens20 + 0.40 · zoo8 + modelo de 00 UTC. El zoo8 lleva 7 ridges "por hora"
que solo tienen coeficientes para las 8 horas evaluadas (00, 03, …, 21 UTC) y pesarían ~424 MB, así que el producto
usa en su lugar **FBn3** (la ridge por píxel que también está dentro de zoo8, con coeficientes guardados en
`models/fbn3_full_coef.npz`, 5 MB) a **todas** las horas:

- **producto = 0.60 · promedio de las U-Nets + 0.40 · FBn3**, HR recortada a [0, 100];
- a las 00 UTC: α · modelo de 00 UTC + (1 − α) · mezcla, con los α de C15a (RH 0.56, T 0.97, U 0.97, V 0.96).

Brecha medida con la métrica oficial en las horas evaluadas, con los mismos miembros de validación que
`train/exp/t29/t29_eval.py` (nada ajustado en las validaciones; `brecha_c15a.json`):

| | V1 (junio) | VM (mayo) |
|---|---|---|
| Análogo de C15a (0.60 ens + 0.40 zoo8 + 00 UTC) | 0.49308 | 0.44189 |
| **Producto** (0.60 ens + 0.40 FBn3 + 00 UTC) | **0.48426** | **0.43613** |
| Brecha producto − C15a | **−0.0088** | **−0.0058** |
| Días en que el producto es peor | 28 / 29 | 25 / 30 |
| Sensibilidad 0.80 / 0.20 (= análogo de C13h, Kaggle 0.50251) | 0.48312 | 0.42918 |
| Sensibilidad 0.70 / 0.30 | 0.48450 | 0.43319 |
| Sensibilidad 0.50 / 0.50 | 0.48240 | 0.43798 |
| Solo U-Nets + 00 UTC | 0.47558 | 0.41806 |

El producto queda por encima del análogo de C13h (+0.0011 / +0.0070) y por debajo del de C15a; en Kaggle se esperaría
algo entre 0.5025 (C13h) y 0.5108 (C15a). Fuera de las horas evaluadas no hay referencia de C15a; el producto en
todas las horas da 0.46914 / 0.41375 (no es la métrica oficial).

**Verificación** (`verificar --horas 168`): sobre el GFS de test de la competencia, las 20 U-Nets del motor reproducen
las predicciones de test guardadas en el entrenamiento con diferencia máxima RH 0.055, T 0.128, U 0.018, V 0.010
(paso de float16 de los archivos guardados más ruido CPU vs GPU); FBn3 coincide en el 99.7 % de los valores tras
redondear a float16 (máx. T 0.125 = medio paso); el modelo de 00 UTC es idéntico (0.0).

**Cómo se arma.** La clase `UNet` se ejecuta desde `train/exp/unet.py` (no se copia) y la entrada replica
`make_batch` para las opciones que usan los 20 miembros, con la normalización de `models/norm_stats.npz`; FBn3 usa
las mismas variables que `train/exp/fam2/fam_b.py`; el modelo de 00 UTC es `train/exp/t25/h00.py`; la mezcla es
`bh_repro.assemble` extendida a todas las horas (un test lo comprueba).

## Tiempo y memoria (CPU de 4 núcleos, 2 hilos, sin GPU)

Corrida real del 28/11/2026 19:00 UTC con GFS en vivo: descarga 96 s (83 h × 221 puntos), modelo 98 s (20 U-Nets
96 s, FBn3 1 s, 00 UTC y mezcla 1 s), memoria pico 0.65 GB. Segunda corrida 8 min después: GFS desde la caché, 1 min
28 s en total, 0.64 GB, `pronostico.json` 84 KB. Con `--miembros 2` el modelo tarda ~10 s.
