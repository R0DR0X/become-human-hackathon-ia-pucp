# Investigación inicial · BECOME HUMAN

Notas de arranque (25 nov 2026). Fuentes al final de cada punto.

## 1. El reto en una línea

GFS 17×13 (~27 km) → WRF 70×35 (3 km) para RH, T, U, V en la Cordillera Blanca.
Train: 18 feb – 30 jun 2024 (temporada húmeda). Test: 2 jul – 4 ago 2024 (temporada seca). **Hay un cambio de estación.**

### Métrica oficial (tomada de `train/validacion.ipynb` del equipo GAIA Lab)

```
score = 1 − ¼ · (RMSE_RH/25.360 + RMSE_T/2.0652 + RMSE_U/2.6776 + RMSE_V/2.0876)
```

- Solo se evalúa a las 00, 03, …, 21 UTC, en todos los píxeles.
- Las constantes son el RMSE de la climatología sobre el test.
- El starter da ~0.34 local y ~0.43 en Kaggle porque se normaliza con su propia climatología de validación. Validen con estas constantes fijas.

## 2. Plan de modelo (por prioridad)

1. **Cambiar el objetivo.** El starter predice la anomalía respecto a la climatología feb–jun, que es húmeda. Mejor: baseline B = GFS interpolado a 70×35 (volteado N↔S) + corrección de terreno (media Y−GFS por celda y hora, o gradiente térmico ≈ −6.5 K/km). La red predice Y − B. El GFS ya trae la señal de la temporada seca.
2. **U-Net residual chica a 70×35** (1–5 M parámetros, padding a 72×36). Entradas: GFS upsampleado t-2..t (probar t-5..t+2, porque todo el X de test está disponible), DEM, pendiente/aspecto, lat/lon, sin/cos de la hora. **Sin día del año** (obligaría a extrapolar).
3. Pérdida MSE ponderada por 1/constante de cada variable. Recortar RH a [0, 100].
4. Validación temporal: V1 = todo junio (lo más parecido a la temporada seca). Entrenamiento final con todo y el número de épocas elegido en V1.
5. Ensamble de 5–10 semillas + mezcla con el baseline. Sin flips ni rotaciones (el terreno y la dirección del viento no son simétricos).
6. Descartar: difusión/CorrDiff, GANs, SwinIR/FNO (poca data y la métrica es RMSE).

Referencias:
- Carhuancho et al. 2025 (ConvLSTM, paper de referencia): https://doi.org/10.1016/j.aiig.2025.100143 · tesis PUCP http://hdl.handle.net/20.500.12404/33909
- RCM-Emulator (U-Net, Doury): https://github.com/antoinedoury/RCM-Emulator
- DeepSD (reinyecta elevación por escala): https://github.com/tjvandal/deepsd
- CorrDiff (NVIDIA, solo la parte de regresión aplica): https://github.com/NVIDIA/physicsnemo/tree/main/examples/weather/corrdiff
- Repos de otros equipos: GAIA-Lab (starter + Streamlit "Ganado Protegido"), Vicuña, Cumira (plantilla sin cambios).

## 3. Producto: alerta temprana de incendios, heladas y viento

**Contexto 2026 (Áncash):** 224 incendios forestales al 20 oct 2026 vs 180 en todo 2025 (+24%). ~900 ha afectadas en el Parque Nacional Huascarán (Llanganuco, oct 2026).
- https://andina.pe/agencia/noticia-ancash-supera-cifra-incendios-forestales-2025-y-alcanza-los-224-siniestros-este-ano-1096667.aspx
- https://ancashnoticias.com/2026/10/12/seis-incendios-forestales-afectan-900-hectareas-del-parque-nacional-huascaran/

**Lo que ya existe (verificado el 26 nov 2026):** SENAMHI publica un boletín diario de pronóstico de incendios forestales, a escala nacional y por macrorregión (Sierra/Selva × Norte/Centro/Sur). Considera humedad relativa, viento, precipitación y días consecutivos sin lluvia, más focos de calor VIIRS/MODIS de SERFOR, con condiciones previstas a las 13:00 h para ~2 días. https://www.senamhi.gob.pe/site/incendio/?p=prono-incendio · ejemplo: https://www.senamhi.gob.pe/load/file/02256SENA-1485.pdf

**Brecha real:** ese producto es nacional y por macrorregión, con un solo momento del día. SERFOR *detecta* focos ya activos (satélite). CENEPRED tiene escenarios estáticos. Nadie da un pronóstico **horario a 3 km, por quebrada**, del peligro meteorológico de incendio en la Cordillera Blanca, donde una celda de 27 km promedia nevados de 6000 m con valles de 3000 m. Nuestro aporte no es "el primer índice de incendios", sino **resolución en terreno complejo + niveles de acción por sector**.

### Índices calculables solo con T, RH y viento

- **Fosberg (FFWI)**, el principal: usa T, RH y viento horarios, sin memoria de días previos. https://rdrr.io/cran/firebehavioR/src/R/fireIndex_function.R
- **Hot-Dry-Windy (HDW)** = viento × déficit de presión de vapor. https://www.mdpi.com/2073-4433/9/7/279
- Angström, Chandler Burning Index y Nesterov (este último necesita lluvia).
- Helada: T ≤ 0 °C. Viento: √(U² + V²).

### Productos parecidos para tomar ideas

- EFFIS (Europa): percentil del índice respecto a 40 años.
- Australia AFDRS: 4 niveles, cada uno ligado a una acción ("prepárate", "actúa ya"). https://afdrs.com.au/
- INPE Queimadas (Brasil), Watch Duty (EE. UU., suscripción por zona).
- `MoussaabBadla/algeria-fire-map`: FIRMS + FWI en mapa interactivo.

### Concepto propuesto (borrador)

Nombre tentativo: **Nina Alerta** (*nina* = fuego en quechua; confirmar con un hablante).

> "SENAMHI avisa 'sierra centro'. Nosotros avisamos *tu quebrada*, 48 h antes."

- Usuarios: COER Áncash, oficinas de gestión de riesgo de municipalidades, guardaparques del Huascarán. También agricultores (ventana de quema), guías de montaña.
- Funciones:
  1. Mapa horario de 3 km del peligro de incendio a 48 h (FFWI + HDW, 4 niveles con acción).
  2. "Ventana de quema" por distrito: horas en que quemar rastrojo está prohibido o es seguro.
  3. Alertas de helada y viento fuerte por banda de altitud.
  4. Cruce con focos de NASA FIRMS: si hay un foco en zona de peligro alto, alerta urgente con hacia dónde lo empuja el viento.
  5. Boletín diario redactado por un LLM a partir de números por distrito (plantilla fija, cifras en el texto).
  6. Canales: SMS a los suscriptores (suscripción por lugar o por celda de 3 km), correo diario; WhatsApp como extra. En el producto se implementó el SMS con SMSGate (gratis, con un celular Android con chip peruano) o Twilio (sin celular), con textbee como alternativa; el bot de Telegram planteado al inicio se descartó.
- Validación para el pitch: correr los índices sobre los incendios de sep–oct 2026 (Llanganuco, Masin, Huasta). Usar "lo marcamos rojo 36 h antes" **solo si los datos lo muestran**.

### Alcance: alerta multiamenaza (pedido del equipo, 26 nov)

> "no solo queremos enfocarnos en incendios sino tambien en congeladads que afectan osea predecir todos los fenomenos que puedan afectar a personas de manera directa e indirecta"

El producto cubre todo fenómeno que se pueda derivar de las salidas del modelo (T, HR, U, V a 3 km por hora, más el relieve):

| Fenómeno | Cómo se calcula | A quién afecta |
|---|---|---|
| Peligro meteorológico de incendio | Fosberg FFWI / HDW (T, HR, viento) | Guardaparques, municipios, comunidades que queman rastrojo |
| Heladas | T ≤ 0 °C (y ≤ −3, −6) por banda de altitud y hora | Agricultores (papa, maíz), ganaderos, salud |
| Frío extremo / sensación térmica | Wind chill (T + viento) | Niños y adultos mayores en zonas altas, ganado (alpacas), montañistas |
| Viento fuerte | √(U²+V²) y ráfagas estimadas | Techos, tendido eléctrico, propagación de fuego, drones, transporte |
| Aire muy seco | HR baja | Salud respiratoria, estrés hídrico de cultivos, propagación de fuego |
| Nivel de congelamiento | Altitud de la isoterma de 0 °C con el DEM | Montañismo, deshielo de glaciares |
| Grados-día positivos en glaciar | T > 0 °C acumulada sobre ~4800 m | Indirecto: deshielo, riesgo de aluvión / GLOF (indicador, no predicción) |
| Calor en valles | Índice de calor (T + HR) | Trabajadores agrícolas en valles bajos |

**Estado: diseño del producto en pausa** (pedido del equipo, 26 nov: "aun no diseñemos el producto pero guardalo para hacerlo despues"). Al retomarlo: incluir **solo los fenómenos que de verdad ocurren** en la zona, verificados con la salida del modelo sobre el periodo de test (por ejemplo, si el calor en valles nunca pasa un umbral útil, se descarta).

Fuera de alcance del modelo: lluvia, huaicos y deslizamientos (no hay precipitación en la salida). Se pueden mostrar como capa complementaria de Open-Meteo, pero siempre etiquetados como "no es salida de nuestro modelo".

### Pendiente de verificar

- Fórmula de humedad de equilibrio de Simard y el umbral de Angström (vienen de memoria, no de fuente).
- Si el FFWI funciona para pajonal de puna.
- Cómo funciona la "Alerta Distrital Preventiva" de SERFOR.
