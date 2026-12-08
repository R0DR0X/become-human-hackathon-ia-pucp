# Reporte del producto · BECOME HUMAN

**Integrantes:** [PENDIENTE: nombres del equipo]
**Producto:** Nina Alerta, web responsive con avisos por SMS: https://nina-alerta.rodrigopianto2005.workers.dev
**Video pitch:** [PENDIENTE: link al video]

---

## 1. ¿Qué modelo o arquitectura usaron?

Usamos un ensamble de 20 U-Net residuales con el mismo peso cada una. Cada red recibe el GFS de las horas t−2 a t+2 (HR, T, U y V) interpolado a la grilla de 3 km, el relieve y mapas estáticos aprendidos. También recibe la hora del día y el sesgo medio del GFS por hora y píxel. La red predice la corrección sobre "GFS + sesgo", normalizada por las constantes C de la métrica. La pérdida es el error cuadrático de cada variable dividido por C², y los pesos que se guardan son el promedio exponencial (EMA 0.999) de 40 épocas. Las 20 redes varían en ancho, semilla y en tres arreglos sugeridos por la literatura: una base termodinámica para HR y T, la diferencia de relieve entre el GFS y el WRF, y la estandarización en dos pasos de Météo-France. Después del ensamble hacemos dos pasos de posproceso:

1. A las 00 UTC, cuando el WRF se reinicia, el viento se promedia con un mapa lineal por píxel.
2. La salida se proyecta sobre los 75 patrones principales de los campos WRF de entrenamiento (PCA), lo que suaviza el ruido sin perder detalle útil.

Validamos con cortes temporales que imitan la distancia entre el entrenamiento y el test:

- **Junio:** entrenando hasta el 30 de mayo.
- **Mayo:** entrenando hasta el 30 de abril.

Cada idea nueva solo entró si mejoraba en los dos meses.

| | |
|---|---|
| Arquitectura | Ensamble de 20 U-Net residuales sobre GFS + sesgo, con un ajuste lineal del viento a las 00 UTC y una proyección PCA (k = 75) |
| Parámetros / tamaño de los pesos | 146,5 millones en total (de 4,6 a 8,2 millones por red); 285 MB en fp16 |
| Score en el leaderboard público | 0,49673 (envío C10) |
| Score en tu validación local | 0,4764 en junio y 0,4187 en mayo (métrica oficial, horas evaluadas) |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | Unos 15 s con 2 GPU T4 de Kaggle (los 33 días del test toman 507 s); unos 2 min en el CPU de una laptop |

El notebook `train/submission_notebook.ipynb` reproduce el envío de dos formas:

- **Modo predecir:** usa los pesos del dataset privado de Kaggle `bh-weights`.
- **Modo entrenar:** reentrena las 20 redes en unos 68 min con 2 GPU T4, con semillas fijas.

## 2. ¿Para quién es y qué problema le resuelve?

Una sola app con dos vistas:

- **Vista de autoridad:** para la oficina de gestión de riesgos de la municipalidad, el COER Áncash y los guardaparques del Parque Nacional Huascarán.
- **Vista de productor:** para los agricultores y ganaderos del Callejón de Huaylas.

Hoy SENAMHI publica el peligro de incendio por macrorregión ("sierra norte") y para un solo momento del día. Con eso, una municipalidad no sabe qué quebrada va a estar en peligro ni a qué hora. Un productor de Marcará tampoco sabe si esta noche helará en su chacra a 3 300 m o solo en la puna.

Con Nina Alerta, cada uno puede decidir distinto:

- **La municipalidad** suspende las quemas agrícolas en los distritos y horas de peligro alto, y avisa a las brigadas antes de que haya fuego.
- **El productor** cubre o riega la papa la tarde antes de una helada, guarda a las crías y elige la hora segura para quemar rastrojo.

## 3. ¿Cuál es la propuesta de valor del producto?

Es un aviso hora por hora, a 3 km, de cuatro peligros para las próximas 72 horas: helada, incendio (o quema de rastrojo que se escapa), viento fuerte y aire muy seco. Cada aviso trae la acción concreta que hay que tomar.

El productor abre la web, toca **"Usar mi ubicación"** y ve cómo le va a ir **hoy, esta noche y mañana** en su celda de 3 km: una tarjeta por peligro con color, icono y palabra (nunca solo color) y una sola acción ("cubre o riega tus cultivos en la tarde y guarda a las crías"). Si no quiere dar su ubicación, busca su pueblo en una lista. La autoridad ve el mapa de la región sobre OpenStreetMap, elige peligro y hora, y tiene el ranking de lugares y el boletín del día.

El contexto lo hace urgente. En Áncash hubo 224 incendios forestales hasta el 20 de octubre de 2026, un 24 % más que en todo 2025, y unas 900 ha quemadas en el Huascarán. Una helada sin aviso puede costarle a una familia toda la campaña de papa.

## 4. ¿Por qué tu producto es diferente a algo usual?

**Una app del clima común no ve el relieve.** Usa el GFS a 27 km, que promedia en una sola celda los nevados de 6 000 m y los valles de 2 500 m. Nuestro modelo baja ese pronóstico a celdas de 3 km, donde sí se distingue la ladera de la quebrada.

**No mostramos números sueltos, sino niveles con acción.** Inspirados en el sistema australiano AFDRS, usamos cuatro niveles: sin aviso, Moderado (estar atento), Alto (prepararse) y Extremo (actuar ya).

**El aviso llega por el canal que ya usan.** Es un SMS a las 06:00, solo los días con peligro: funciona en cualquier celular, sin datos ni app. Los días sin peligro no se manda nada, para que nadie se acostumbre a ignorar los mensajes.

## 5. ¿Cómo usa el producto la salida de tu modelo?

El flujo de punta a punta, cada día:

1. Descargamos el pronóstico GFS actual de Open-Meteo para la zona: las mismas 4 variables y la misma fuente que la competencia.
2. Lo pasamos por los **mismos pesos** del envío de Kaggle. Salen mapas horarios de 3 km de HR, T, U y V para 72 h.
3. En cada celda y hora llevamos T, HR y el viento (√(U² + V²)) a cuatro niveles (0 sin aviso, 1 Moderado, 2 Alto, 3 Extremo) con estos umbrales, los que usa hoy la versión publicada:

   | Peligro | Nivel 1 · Moderado | Nivel 2 · Alto | Nivel 3 · Extremo |
   |---|---|---|---|
   | Helada | T ≤ 2 °C | T ≤ 0 °C | T ≤ −3 °C |
   | Incendio / quema | HR < 40 % y viento ≥ 3 m/s, o HR < 30 % | HR < 30 % y viento ≥ 6 m/s | HR < 30 % y viento ≥ 8,3 m/s |
   | Viento fuerte | ≥ 8 m/s (29 km/h) | ≥ 10,8 m/s (39 km/h) | ≥ 13,9 m/s (50 km/h) |
   | Aire muy seco | HR < 40 % | HR < 30 % | HR < 20 % |

   La helada de nivel 2 es la helada meteorológica de SENAMHI (≤ 0 °C); los demás umbrales salen de la literatura y son provisionales. La "ventana de quema" son al menos 2 horas seguidas de 07:00 a 16:00 con viento < 4 m/s y HR ≥ 40 %.
4. El motor (`app/engine`, en una PC siempre encendida) publica el JSON de 72 h (grillas de niveles comprimidas + 17 lugares con nombre) en un Cloudflare Worker (`cloudflare/`), que sirve la web y la API.
5. La web lee ese JSON: el productor ve su celda o su lugar; la autoridad ve el mapa. Los boletines de texto salen de plantillas fijas con las cifras ya calculadas: no hay un LLM inventando números.
6. Cada mañana a las 06:00 el Worker revisa a cada suscriptor de SMS, busca el peor peligro de las próximas 24 h en su lugar o en su celda de 3 km y, si hay al menos nivel 1, le manda un SMS de 300 caracteres como máximo (2 segmentos, sin tildes para no pasar a Unicode), por ejemplo: *"Nina Alerta: HELADA ALTO (nivel 2 de 3) en Huaraz desde mar 8, 02:00. Cubre o riega tus cultivos en la tarde y guarda a las crias. BAJA en nina-alerta.rodrigopianto2005.workers.dev/baja"*.

**SMS, consentimiento y baja.** El alta pide el celular y una casilla de consentimiento explícita (se guarda el texto aceptado y la fecha); se guarda solo el número, el lugar o la celda y, si usó su ubicación, sus coordenadas redondeadas a ~100 m. Cada SMS trae el enlace de baja (`/baja/`), que borra el número. Los SMS salen por [textbee](https://github.com/textbee/textbee): una app Android con un chip peruano que envía los SMS que pide nuestra API (gratis hasta 50 al día). Mientras no se configura la clave, el Worker usa un enviador simulado que registra cada mensaje, así la demo funciona de punta a punta. **Camino a producción:** el mismo enviador se cambia por un agregador de SMS local (envío masivo con remitente propio) o, para avisos de emergencia, por el Sistema de Mensajería de Alerta Temprana de Emergencias (SISMATE) que opera el MTC y activa INDECI, que llega a todos los celulares de una zona sin suscripción.

## 6. Limitaciones y próximos pasos

**Del modelo:**

- **El viento es la variable más débil.** Su error normalizado es de 0,60 a 0,66 en U y de 0,71 a 0,75 en V, contra unos 0,3 en HR. Los avisos de viento se presentan con más cautela.
- **El error crece con las horas desde el reinicio diario del WRF a las 00 UTC.** Es bajo de madrugada y más alto por la tarde.
- **Entrenamos con febrero a junio de 2024, y la época seca de julio y agosto es más seca y ventosa.** Por eso el modelo extrapola en esas condiciones.
- **El modelo no predice lluvia ni huaicos.** La app lo dice en pantalla y deriva a SENAMHI.

**Del producto:**

- **Cobertura:** la grilla de 3 km del modelo solo cubre el Callejón de Huaylas y Conchucos (de −10,26° a −8,40° de latitud y de −78,03° a −77,10° de longitud). Fuera de esa franja la web lo dice ("fuera de cobertura") y ofrece la lista de lugares.
- **SMS:** el plan gratis de textbee permite 50 SMS al día y depende de un celular encendido con saldo; para más de unas decenas de suscriptores hace falta un agregador o SISMATE.
- Los umbrales de nivel salen de la literatura y hay que calibrarlos con la gente de la zona.
- La validación con incendios reales queda pendiente. Comparar los avisos con los incendios de setiembre y octubre de 2026 (Llanganuco, Masin, Huasta) es nuestro primer paso.

**Con más tiempo:** agregaríamos focos de calor de NASA FIRMS para alertar hacia dónde empuja el viento un incendio activo, y el boletín en quechua.
