# Reporte del producto · BECOME HUMAN

**Integrantes:** pendiente de confirmar por el equipo
**Producto:** Nina Alerta, web responsive y bot de WhatsApp/Telegram (en construcción; el link se agrega al publicarla)
**Video pitch:** pendiente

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

Es un aviso hora por hora, a 3 km y por distrito, de cinco peligros para las próximas 72 horas: incendio, helada, viento fuerte, aire muy seco y frío extremo. Cada aviso trae la acción concreta que hay que tomar.

El contexto lo hace urgente. En Áncash hubo 224 incendios forestales hasta el 20 de octubre de 2026, un 24 % más que en todo 2025, y unas 900 ha quemadas en el Huascarán. Una helada sin aviso puede costarle a una familia toda la campaña de papa.

## 4. ¿Por qué tu producto es diferente a algo usual?

**Una app del clima común no ve el relieve.** Usa el GFS a 27 km, que promedia en una sola celda los nevados de 6 000 m y los valles de 2 500 m. Nuestro modelo baja ese pronóstico a celdas de 3 km, donde sí se distingue la ladera de la quebrada.

**No mostramos números sueltos, sino niveles con acción.** Inspirados en el sistema australiano AFDRS, usamos cuatro niveles: sin aviso, Moderado (estar atento), Alto (prepararse) y Extremo (actuar ya).

**El aviso llega por el canal que ya usan.** Es un mensaje de WhatsApp o Telegram a las 06:00, y otro solo si el nivel sube. No hay que abrir ninguna app.

## 5. ¿Cómo usa el producto la salida de tu modelo?

El flujo de punta a punta, cada día:

1. Descargamos el pronóstico GFS actual de Open-Meteo para la zona: las mismas 4 variables y la misma fuente que la competencia.
2. Lo pasamos por los **mismos pesos** del envío de Kaggle. Salen mapas horarios de 3 km de HR, T, U y V para 72 h.
3. Con esos mapas y el relieve calculamos:
   - el peligro de incendio, con el índice de Fosberg (FFWI) y el Hot-Dry-Windy, que solo necesitan T, HR y viento;
   - la helada (T ≤ 0, −3 y −6 °C);
   - el viento (√(U² + V²));
   - el aire seco (HR);
   - el frío por sensación térmica.
4. Cada valor se lleva a los cuatro niveles y se resume por distrito y banda de altitud.
5. La web muestra el mapa y el boletín, y el bot envía el mensaje a los suscritos. Un LLM solo redacta el texto del boletín a partir de una plantilla fija con las cifras ya calculadas: no inventa números.

## 6. Limitaciones y próximos pasos

**Del modelo:**

- **El viento es la variable más débil.** Su error normalizado es de 0,60 a 0,66 en U y de 0,71 a 0,75 en V, contra unos 0,3 en HR. Los avisos de viento se presentan con más cautela.
- **El error crece con las horas desde el reinicio diario del WRF a las 00 UTC.** Es bajo de madrugada y más alto por la tarde.
- **Entrenamos con febrero a junio de 2024, y la época seca de julio y agosto es más seca y ventosa.** Por eso el modelo extrapola en esas condiciones.
- **El modelo no predice lluvia ni huaicos.** La app lo dice en pantalla y deriva a SENAMHI.

**Del producto:**

- Los umbrales de nivel salen de la literatura y hay que calibrarlos con la gente de la zona.
- La validación con incendios reales queda pendiente. Comparar los avisos con los incendios de setiembre y octubre de 2026 (Llanganuco, Masin, Huasta) es nuestro primer paso.

**Con más tiempo:** agregaríamos focos de calor de NASA FIRMS para alertar hacia dónde empuja el viento un incendio activo, y el boletín en quechua.
