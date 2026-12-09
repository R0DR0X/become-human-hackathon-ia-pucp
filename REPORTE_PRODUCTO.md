# Reporte del producto · BECOME HUMAN

**Integrantes:** Rodrigo Pianto, Tania Usca
**Producto:** Nina Alerta, web responsive con avisos por SMS: https://nina-alerta.rodrigopianto2005.workers.dev
**Video pitch:** [PENDIENTE: link al video]

---

## 1. ¿Qué modelo o arquitectura usaron?

Hay dos versiones del modelo: la de los envíos finales de Kaggle y la que corre hoy en el producto. Las dos parten de la misma pieza base.

**Pieza base: 20 U-Net residuales (ens20).** Cada red recibe el GFS de las horas t−2 a t+2 (HR, T, U y V) interpolado a la grilla de 3 km, el relieve y mapas estáticos aprendidos. También recibe la hora del día y el sesgo medio del GFS por hora y píxel. La red predice la corrección sobre "GFS + sesgo", normalizada por las constantes C de la métrica. La pérdida es el error cuadrático de cada variable dividido por C², y los pesos que se guardan son el promedio exponencial (EMA 0.999) de 40 épocas. Las 20 redes varían en ancho, semilla y en tres arreglos sugeridos por la literatura: una base termodinámica para HR y T, la diferencia de relieve entre el GFS y el WRF, y la estandarización en dos pasos de Météo-France.

**Envíos finales de la competencia: C29u (limpio) y C29um2.** Combinan varias familias de modelos con pesos fijos:

1. **Hueco de redes:** la mitad son 3 redes Da de doble grilla (una rama gruesa que ve todo el GFS de 17×13 y una rama fina a 3 km); la otra mitad es 0,5 · ens20 + 0,5 · el promedio de 6 U-Net extra. Las 3 Da y las 6 U-Net extra se entrenan con pérdida L1 la mayor parte de las épocas y luego con MSE, con todos los datos.
2. **Zoo de ridges locales por hora:** regresiones ridge agrupadas por celda GFS, ajustadas por separado para cada hora evaluada con pesos gaussianos en la hora, más un miembro de régimen seco que da peso completo a los días desde el inicio de la estación seca (26 de mayo) y menos a los anteriores. Hay además un miembro LightGBM.
3. **Rollout lineal desde las 00 UTC:** un modelo lineal sobre componentes principales que avanza hora a hora desde el campo de las 00 UTC; pesa 0,15 en HR y T, 0,10 en V y 0 en U.
4. **Modelo de 00 UTC:** a las 00 UTC, cuando el WRF se reinicia, la salida se mezcla con una ridge por píxel entrenada solo con esas horas. La HR de las 00 UTC se reconstruye con una base física, sin el zoo.
5. En viento, una compuerta por distancia pasa peso de las redes al zoo los días en que el GFS se aleja del clima de entrenamiento.

C29um2 es C29u más un desplazamiento medio en HR (03 a 21 UTC) y en V. Sus dos constantes se ajustaron con sondeos del leaderboard público, así que C29u es el envío limpio y C29um2 el de mejor score público.

**Motor del producto (`app/engine`).** El zoo completo solo tiene coeficientes para las 8 horas evaluadas, y el producto necesita 72 horas seguidas. Por eso el motor usa una versión más simple, la del envío C15a (0,51077 en el público): 0,60 · ens20 + 0,40 · una sola ridge del zoo (GLtau30, ajustada para todas las horas con armónicos de la hora y más peso en los últimos 30 días). A las 00 UTC se mezcla con el mismo modelo de 00 UTC. En validación, esta mezcla queda en 0,48797 en junio (C15a: 0,49308) y 0,44220 en mayo (C15a: 0,44189) (`app/engine/brecha_c15a.json`).

Validamos con cortes temporales que imitan la distancia entre el entrenamiento y el test:

- **Junio:** entrenando hasta el 30 de mayo.
- **Mayo:** entrenando hasta el 30 de abril.

Cada idea nueva solo entró si mejoraba en los dos meses.

| | |
|---|---|
| Arquitectura | Envíos finales: mezcla de redes (20 U-Net + 6 U-Net L1→MSE + 3 redes Da de doble grilla), zoo de ridges locales por hora con miembro de régimen seco, LightGBM, rollout lineal desde las 00 UTC y modelo de 00 UTC. Producto: 0,60 · 20 U-Net + 0,40 · ridge GLtau30 + modelo de 00 UTC |
| Parámetros de las redes | Envíos finales: 222,2 millones (20 U-Net 146,5 M, de 4,6 a 8,2 M por red; 6 U-Net de 8,2 M; 3 Da de 8,8 M). Producto: 146,5 millones (solo las 20 U-Net), 285 MB en fp16 |
| Score en el leaderboard público | C29u 0,51510 (limpio) y C29um2 0,51575 (con desplazamiento medio ajustado en el público) |
| Score en tu validación local | C29u: 0,4999 en junio y 0,4514 en mayo (métrica oficial, horas evaluadas). Producto: 0,4880 en junio y 0,4422 en mayo |
| Tiempo de inferencia y hardware | Producto: 72 h de pronóstico en unos 2 min 40 s en un CPU de 4 núcleos sin GPU (153 s de modelo). Envíos: el notebook rehace C29u y C29um2 en unos 45 min en un kernel CPU de Kaggle para los 33 días del test |

El notebook `train/submission_notebook.ipynb` reproduce los envíos con un parámetro `TARGET`, usando pesos guardados en datasets privados de Kaggle. Se verificó en kernels privados de Kaggle que reproduce los envíos finales C29u y C29um2: mismas 646 800 filas, diferencia máxima 0,014 en T y diferencia media menor que 6·10⁻⁶.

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
2. Lo pasamos por el motor del producto (sección 1): las **mismas 20 U-Net** de la competencia, la ridge GLtau30 y el modelo de 00 UTC. Salen mapas horarios de 3 km de HR, T, U y V para 72 h.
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

**SMS, consentimiento y baja.** El alta pide el celular y una casilla de consentimiento explícita (se guarda el texto aceptado y la fecha); se guarda solo el número, el lugar o la celda y, si usó su ubicación, sus coordenadas redondeadas a ~100 m. Cada SMS trae el enlace de baja (`/baja/`), que borra el número. Los SMS salen primero por [SMSGate](https://docs.sms-gate.app/) (código abierto y gratis: un celular Android con chip peruano envía los SMS que pide nuestra API) o, si no está configurado, por [Twilio](https://www.twilio.com/docs/messaging) (API de SMS que no necesita celular; la cuenta de prueba envía a números verificados); [textbee](https://github.com/textbee/textbee) queda como alternativa. El Worker usa el primer proveedor (en ese orden) cuyas credenciales estén configuradas. Mientras no hay ninguna, usa un enviador simulado que registra cada mensaje, así la demo funciona de punta a punta. **Camino a producción:** el mismo enviador se cambia por un agregador de SMS local (envío masivo con remitente propio) o, para avisos de emergencia, por el Sistema de Mensajería de Alerta Temprana de Emergencias (SISMATE) que opera el MTC y activa INDECI, que llega a todos los celulares de una zona sin suscripción.

## 6. Limitaciones y próximos pasos

**Del modelo:**

- **El viento es la variable más débil.** Su error normalizado es de 0,60 a 0,66 en U y de 0,71 a 0,75 en V, contra unos 0,3 en HR. Los avisos de viento se presentan con más cautela.
- **El error crece con las horas desde el reinicio diario del WRF a las 00 UTC.** Es bajo de madrugada y más alto por la tarde.
- **Entrenamos con febrero a junio de 2024, y la época seca de julio y agosto es más seca y ventosa.** Por eso el modelo extrapola en esas condiciones.
- **El modelo no predice lluvia ni huaicos.** La app lo dice en pantalla y deriva a SENAMHI.

**Del producto:**

- **Cobertura:** la grilla de 3 km del modelo solo cubre el Callejón de Huaylas y Conchucos (de −10,26° a −8,40° de latitud y de −78,03° a −77,10° de longitud). Fuera de esa franja la web lo dice ("fuera de cobertura") y ofrece la lista de lugares.
- **SMS:** SMSGate y textbee dependen de un celular encendido con saldo; la prueba de Twilio tiene crédito limitado y solo envía a números verificados; para más de unas decenas de suscriptores hace falta un agregador o SISMATE.
- Los umbrales de nivel salen de la literatura y hay que calibrarlos con la gente de la zona.
- La validación con incendios reales queda pendiente. Comparar los avisos con los incendios de setiembre y octubre de 2026 (Llanganuco, Masin, Huasta) es nuestro primer paso.

**Con más tiempo:** agregaríamos focos de calor de NASA FIRMS para alertar hacia dónde empuja el viento un incendio activo, y el boletín en quechua.
