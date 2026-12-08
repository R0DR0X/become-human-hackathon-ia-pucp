# Curso intensivo · Cómo se entrena un modelo, y cómo lo hicimos en Become Human

Este curso es para alguien listo que nunca entrenó un modelo. Va de los conceptos al código, y cada concepto se
explica con algo que de verdad hicimos en esta competencia (Hackathon IA PUCP 2026: GFS a 27 km → WRF a 3 km en la
Cordillera Blanca).

## 0. Mapa del curso y cómo usarlo

| Parte | Qué aprendes | Tiempo de lectura |
|---|---|---|
| 1. Fundamentos | Qué es aprender de datos, pérdida, gradiente, sobreajuste, regularización, ensambles | 40 min |
| 2. Validación honesta | Cómo saber si un modelo es bueno sin engañarte | 25 min |
| 3. El problema | GFS, WRF, downscaling, residuo, el arranque de las 00 UTC | 20 min |
| 4. Nuestro camino | Cada paso, en orden, con su número | 40 min |
| 5. Ingeniería | Reproducibilidad, cómputo, envíos, organización | 15 min |
| 6. Del modelo al producto | Nina Alerta: motor, peligros, web y bot | 10 min |
| 7. Glosario | Las palabras del curso en una línea | consulta |
| 8. Ejercicios | Cinco prácticas con soluciones guía | 2–3 h |
| 9. Lecturas | Las fuentes que usamos | consulta |

**Convenciones.**

- **L#** es una entrada del registro del proyecto (`odd/tasks/model-iteration.md`, sección `## Log`). **T#** es una
  tarea y **S#** un pedido del usuario del mismo archivo. Todo número de este curso sale del Log o de los reportes
  `train/exp/t28/REPORT.md` y `train/exp/t39/REPORT.md`. Si algo no se midió, se dice "no medido".
- **V1** es el fold de validación de junio y **VM** el de mayo (sección 2.1).
- **r** es el error normalizado de una variable, `r = RMSE / C` (sección 1.3). r = 1 es tan malo como la
  climatología; r = 0 es perfecto.
- "LB" es el leaderboard (tabla de posiciones) de Kaggle.
- Las rutas como `train/common.py:39` apuntan a un archivo y una línea.

**Cómo usarlo.** Lee las partes 1 y 2 aunque ya sepas algo: todo lo demás depende de ellas. Luego la parte 3 te da
el problema y la 4 la historia. Haz al menos los ejercicios 1, 2 y 4: no se aprende a entrenar modelos sin
entrenar alguno.

---

## 1. Fundamentos

### 1.1 Aprender de datos: entrada, objetivo, función

Aprender de datos (aprendizaje supervisado) es encontrar una función `f` tal que `f(entrada) ≈ objetivo`, a partir
de muchos ejemplos de pares (entrada, objetivo).

| Pieza | En general | En nuestro caso |
|---|---|---|
| Entrada `X` | Lo que sabes en el momento de predecir | El pronóstico GFS de una hora: 17 × 13 celdas × 4 variables (`train.npz`, `X` de forma (2935, 17, 13, 4)) |
| Objetivo `Y` | Lo que quieres predecir | La simulación WRF de esa misma hora: 70 × 35 píxeles × 4 variables (`Y` de forma (2935, 70, 35, 4)) |
| Función `f` | El modelo, con parámetros que se ajustan | Una U-Net, una regresión ridge, un LightGBM, o un promedio de varios |
| Ejemplos | Pares conocidos para aprender | 2935 horas del 18 de febrero al 30 de junio de 2024 |
| Lo que se evalúa | Pares nuevos, sin el objetivo | 792 horas del 2 de julio al 4 de agosto de 2024 (`test.npz`, sin `Y`) |

"Ajustar" o "entrenar" el modelo es elegir sus parámetros para que se equivoque poco en los ejemplos. La trampa,
y casi todo este curso, es que lo que importa no son los ejemplos, sino los pares nuevos.

### 1.2 Regresión y clasificación

- **Regresión**: el objetivo es un número continuo (temperatura en kelvin, humedad en %). Es nuestro caso.
- **Clasificación**: el objetivo es una categoría ("helada sí / no"). La usamos solo en el producto, y no la
  aprende un modelo: el motor convierte las temperaturas predichas en niveles con umbrales fijos (sección 6).

Una regresión puede tener varias salidas a la vez. La nuestra predice 70 × 35 × 4 = 9800 números por hora.

### 1.3 La función de pérdida y la métrica

La **pérdida** es el número que el entrenamiento minimiza. La **métrica** es el número con el que te califican.
Conviene que se parezcan, pero no tienen que ser iguales.

**Error cuadrático medio (MSE) y su raíz (RMSE).** Para una variable, con predicciones `p` y verdad `y` sobre N
valores:

```
MSE  = (1/N) · Σ (p − y)²
RMSE = √MSE        (en las unidades de la variable: % para RH, K para T, m/s para U y V)
```

El cuadrado castiga mucho los errores grandes. Un hecho clave: **el valor que minimiza el MSE es el promedio
condicional**, es decir, la mejor predicción en RMSE es "lo que pasa en promedio en situaciones como esta". Por eso
un modelo entrenado con MSE da campos algo suaves, y por eso promediar modelos funciona tan bien (sección 1.9).

**La métrica oficial** (S4, `train/common.py:39`):

```
score = 1 − ¼ · ( RMSE_RH / 25.360 + RMSE_T / 2.0652 + RMSE_U / 2.6776 + RMSE_V / 2.0876 )
```

- Se calcula solo a las 00, 03, 06, …, 21 UTC (`train/common.py:34`), en todos los píxeles.
- El RMSE de cada variable junta todos los píxeles y todas las horas evaluadas.

**Por qué se divide por C.** Las cuatro variables tienen unidades distintas: 1 K de error en temperatura no es
comparable con 1 % de humedad. Cada constante C es el RMSE de la **climatología** (el promedio histórico por hora)
sobre el test (`train/common.py:7-8`). Entonces:

- `RMSE / C = 1` significa "tan bueno como la climatología" y deja el score en 0 para esa variable;
- `RMSE / C = 0` es perfecto;
- un score de 0.51 quiere decir que, en promedio, el error es el 49 % del error de la climatología.

Como C sale del test completo, en otro conjunto la climatología no da exactamente 0. En junio da 0.078 (L3) y en el
LB público, que es solo una parte de los días del test, la sample submission (que es la climatología) da 0.09652
(tabla de envíos del Log).

**Ejemplo a mano.** El ensamble BL2 de la tabla de experimentos tuvo en V1 RMSE = (9.00, 0.91, 1.62, 1.49):

```
r = (9.00/25.360, 0.91/2.0652, 1.62/2.6776, 1.49/2.0876) = (0.355, 0.441, 0.605, 0.714)
score = 1 − (0.355 + 0.441 + 0.605 + 0.714) / 4 = 1 − 0.529 = 0.471
```

El Log dice 0.4713. Mira los r: el viento V (0.714) pesa el doble que la humedad (0.355). Esa asimetría guió todo el
proyecto (L19, L24: "el viento es el cuello de botella").

**Pérdida que usamos.** La U-Net minimiza el MSE de cada variable ya dividida por C (`train/exp/unet.py:489-492`), así
que las cuatro pesan como en la métrica. Probamos usar la métrica exacta como pérdida (`--metricloss`): 0.4559 contra
0.4633, sin ganancia (L13).

### 1.4 Cómo aprende una red: descenso de gradiente y backprop

Una red neuronal es una función con millones de parámetros (la U-Net de ancho 64 tiene 8.2 M; tabla de
experimentos, U5). No se pueden elegir a mano. Se ajustan así:

1. Toma un grupo pequeño de ejemplos (un **lote**).
2. Calcula la predicción y la pérdida.
3. Calcula el **gradiente**: para cada parámetro, cuánto cambiaría la pérdida si lo movieras un poquito. El
   gradiente apunta hacia donde la pérdida sube más.
4. Mueve cada parámetro un paso pequeño en la dirección contraria: `θ ← θ − η · gradiente`. η es la **tasa de
   aprendizaje**.
5. Repite.

**Backpropagation** (retropropagación) es solo la forma eficiente de calcular el gradiente: se aplica la regla de la
cadena desde la pérdida hacia atrás, capa por capa. PyTorch lo hace solo con `loss.backward()`.

En nuestro código, el ciclo completo cabe en una pantalla (`train/exp/unet.py:482-511`):

```python
for ep in range(a.epochs):                       # cada época recorre todos los ejemplos
    perm = np.random.permutation(tr_i)            # orden aleatorio, distinto en cada época
    for k in range(0, len(perm), a.bs):           # lotes de 32 horas
        fine, coarse = make_batch(b, a.noise)     # entrada (con un poco de ruido)
        target = (Y_t[b] - base_t[b]) / C_t       # objetivo: el residuo sobre la base, dividido por C
        loss = ...                                # MSE por variable
        loss.backward()                           # backprop
        clip_grad_norm_(..., 1.0)                 # recorta gradientes enormes
        opt.step(); sched.step()                  # paso de AdamW y ajuste de la tasa
        # actualiza la copia EMA de los pesos
```

El optimizador es **AdamW** (`unet.py:463`), una versión de descenso de gradiente que adapta el paso de cada parámetro
y aplica *weight decay* (sección 1.7).

### 1.5 Épocas, lotes y tasa de aprendizaje

| Concepto | Qué es | Nuestro valor (`unet.py:14-27`) |
|---|---|---|
| Época | Una pasada por todos los ejemplos de entrenamiento | 40 |
| Lote (*batch*) | Ejemplos que se usan en un paso | 32 horas |
| Tasa de aprendizaje | Tamaño del paso | 2e-3 como máximo |
| Calendario de la tasa | Cómo cambia la tasa durante el entrenamiento | OneCycle: sube en el primer 15 % y luego baja hasta casi 0 (`unet.py:464`) |

Un paso muy grande hace que la pérdida salte sin bajar; uno muy chico avanza lento. El calendario OneCycle empieza
suave, acelera y termina con pasos diminutos que "asientan" los pesos.

### 1.6 Sobreajuste y subajuste

- **Subajuste**: el modelo es demasiado simple y se equivoca hasta en los ejemplos. Ejemplo: el GFS solo
  interpolado da −0.128 en junio (L3): ni siquiera corrige el desnivel entre la celda de 27 km y el valle.
- **Sobreajuste**: el modelo aprende de memoria los ejemplos, incluido su ruido, y falla en datos nuevos.

Nuestro ejemplo más claro es U6 (tabla de experimentos): la misma U-Net entrenada 80 épocas en lugar de 40. Su mejor
momento en validación fue la época 40 (0.4593); desde ahí el score de validación cayó, y al terminar las 80 épocas
quedó en 0.4350. Seguir entrenando la hizo peor en datos nuevos: eso es sobreajuste.

Otro caso: la U-Net que corregía al zoo de ridges (T31) se ajustó demasiado a su entrenamiento y perdió −0.0361 en
junio (L70).

### 1.7 Regularización

Regularizar es poner trabas al modelo para que no memorice. Usamos todas estas:

| Técnica | Idea | Dónde |
|---|---|---|
| **Ridge (L2)** | Agrega a la pérdida `λ · Σ w²`: los coeficientes grandes cuestan | Todas las ridges: `train/exp/t29/zoo.py:121`, `train/exp/t25/h00.py:69` |
| **Weight decay** | Lo mismo en una red: encoge los pesos un poco en cada paso | AdamW con 1e-2 (`unet.py:22`) |
| **Dropout** | Apaga al azar una parte de las neuronas al entrenar | 0.1 (`unet.py:23`); 0.2 fue neutral (U8, 0.4568) |
| **Ruido en la entrada** | Suma ruido pequeño a las entradas en cada lote | 0.05 (`unet.py:24`) |
| **Early stopping** | Parar antes de sobreajustar | Elegimos 40 épocas mirando U6 |
| **EMA** | Guardar un promedio móvil de los pesos y usar ese | decaimiento 0.999 (`unet.py:25`, `unet.py:498`) |

**La ridge en una fórmula.** Con la matriz de variables estandarizadas `A` (n filas, k columnas) y el objetivo `y`
centrado:

```
w = (AᵀA + λ·n·I)⁻¹ Aᵀ y
```

Con λ = 0 es la regresión lineal de siempre (mínimos cuadrados). Al subir λ, los coeficientes se encogen hacia 0 y
la predicción hacia el promedio. En el zoo, λ es 0.03 o 0.1 por cada fila de peso (`zoo.py:37-43`). Un detalle
interesante: un λ = 1 hace a la ridge mejor sola (0.425 contra 0.402 en V1), pero peor dentro de la mezcla (T39): a
la mezcla le sirven miembros algo menos regularizados, porque el promedio ya regulariza.

**EMA, un óptimo afilado.** Probamos promediar los pesos de otras formas en T10 (L33): SWA perdió −0.0253 en V1, un
decaimiento EMA de 0.998 perdió −0.0214 y uno de 0.9995 perdió −0.037. El 0.999 equivale a detenerse cerca de la
época 30–35. Lección: los hiperparámetros que ya funcionan pueden estar en un punto muy fino.

### 1.8 Sesgo y varianza

El error de un modelo en datos nuevos se puede pensar en tres partes:

```
error esperado = sesgo² + varianza + ruido irreducible
```

- **Sesgo**: el error que comete en promedio por ser demasiado simple (subajuste). Una ridge tiene sesgo alto: solo
  ve relaciones lineales.
- **Varianza**: cuánto cambia el modelo si lo entrenas con otros datos u otra semilla (sobreajuste). Una U-Net tiene
  varianza alta: dos semillas dieron 0.4568 y 0.4618 (U4), así que el ruido de semilla es de ±0.004 (L8).
- **Ruido irreducible**: lo que ninguna función de la entrada puede predecir. Aquí es la parte del WRF que el GFS no
  determina (sección 4.10).

Regularizar cambia varianza por sesgo. Promediar modelos baja la varianza sin subir el sesgo. Juntar familias
distintas (redes y ridges) tapa los errores de una con los aciertos de la otra.

### 1.9 Ensambles: por qué promediar ayuda

Si promedias M modelos igual de buenos, con varianza de error σ² y correlación ρ entre sus errores:

```
varianza del error del promedio = σ² · ( ρ + (1 − ρ) / M )
```

- Si los errores fueran independientes (ρ = 0), el error caería como 1/M.
- Si son casi iguales (ρ cerca de 1), promediar casi no ayuda.

**Nuestros números.**

| Caso | ρ | Qué pasó |
|---|---|---|
| 15 U-Nets entre sí (V1) | 0.94 | Pasar de 20 a 40 miembros vale +0.0001 y de 20 a infinito +0.0003 (T39) |
| U-Nets de 4, 8, 12 y 16 miembros (V1) | — | 0.4694, 0.4722, 0.4742, 0.4740: meseta desde ~12 (L15) |
| Ensamble de U-Nets contra zoo de ridges | 0.89–0.92 | El zoo, peor solo, sumó +0.010 en V1 (L62) |

Con ρ = 0.9 y dos familias igual de buenas, el promedio tiene `0.9 + 0.1/2 = 0.95` veces la varianza: 5 % menos de
error cuadrático. Una tercera familia igual de buena daría `0.9 + 0.1/3 = 0.933`, solo 1.7 % menos que con dos. Esa
es la cuenta con la que T39 acota en ~+0.004 lo que podía aportar cualquier familia nueva.

**La diversidad importa más que la calidad individual.** Ocho U-Nets con variantes distintas dieron 0.4734 contra
0.4722 de ocho U-Nets iguales con otra semilla (L15), aunque ninguna variante ganaba sola. Y los miembros del zoo que
solos sacan 0.37 aportan a la mezcla tanto como los que sacan 0.42 (T28). Regla: **un miembro se juzga por lo que
suma a la mezcla, no por su puntaje solo.**

### 1.10 Modelos lineales, redes, árboles y análogos

| Familia | Cómo funciona | Fortalezas | Debilidades | Nuestro uso |
|---|---|---|---|---|
| **Lineal (ridge)** | Suma ponderada de variables, con penalización L2 | Rápida, estable, sin azar, poca data | Solo relaciones lineales | FBn3, el zoo, el modelo de 00 UTC |
| **Red convolucional (U-Net)** | Filtros que miran vecindarios a varias escalas | Aprende patrones espaciales y no lineales | Necesita GPU, varía con la semilla, sobreajusta | 20 U-Nets (ens20) |
| **Árboles con boosting (LightGBM)** | Muchos árboles chicos, cada uno corrige al anterior | Tablas con muchas variables, no lineal | Una fila por píxel y hora: millones de filas | LGBr, el 10 % de C15c |
| **Análogos (AnEn)** | Busca días pasados parecidos y usa su error | Sin entrenamiento, intuitivo | Necesita un archivo grande de días | AnEnR, en C13a y C14b |

Un resultado que sorprende: los miembros de CPU sin ninguna red, 0.60 zoo8 + 0.40 LGBr, sacaron 0.4756 en V1, más que
el ensamble de 15 U-Nets solo (0.4742) (T28). Con unos 120 días de entrenamiento, un buen modelo lineal es un rival
serio.

---

## 2. Validación honesta

Validar es medir el modelo en datos que no vio. Si lo haces mal, eliges modelos que se ven bien en tu PC y fallan en
Kaggle. Esta parte es la que más nos ahorró envíos.

### 2.1 Partición temporal: V1 y VM

**Nunca uses una partición al azar** en series de tiempo (lo dice el README de la competencia). Si mezclas horas al
azar, la hora 14:00 del 3 de junio queda en entrenamiento y la de 15:00 en validación: son casi iguales y el modelo
parece genial.

Nuestros folds (`train/common.py:48-54`):

| Fold | Entrena con | Valida con | Por qué |
|---|---|---|---|
| **V1** | 18 feb – 31 may | Junio completo | Junio es lo más parecido a la estación seca del test |
| **VM** | 18 feb – 30 abr | Mayo completo | Un segundo fold "hacia adelante" para no depender de un solo mes |

Exigimos ganar en los **dos** folds. Un cambio que gana en junio y pierde en mayo suele ser casualidad o algo propio de
un mes. Ejemplo: el sesgo con validación cruzada (`--xbias`) dio −0.0030 en V1 y +0.0053 en VM (L39): signos opuestos,
no transferible, descartado.

El mes pesa mucho: modelos gemelos entrenados hasta abril sacan 0.311 en junio, contra 0.474 si se entrenan hasta mayo
(L29). Por eso los modelos finales se entrenan con todos los datos (split `full`) antes de predecir el test.

### 2.2 Fuga de información (*leakage*)

Hay fuga cuando el modelo, durante el entrenamiento o la selección, usa algo que no tendría al predecir de verdad. Da
puntajes de validación optimistas. Ejemplos que encontramos o evitamos:

| Fuga | Cómo la evitamos | Dónde |
|---|---|---|
| Los lags (t−2 … t+2) del último día de entrenamiento toman horas del test | Los índices de lag se calculan por separado en cada periodo | `train/exp/unet.py:110`, `train/common.py:82` |
| La base "GFS + sesgo" calculada con las horas de validación | El sesgo por hora y píxel se calcula solo con las filas de entrenamiento del fold | `unet.py:138` |
| Elegir λ de la ridge mirando la validación | λ se elige con los últimos 30 días **dentro** del entrenamiento del fold y luego se reajusta | `train/exp/fam2/fam_b.py:69-73` |
| Pesos de mezcla ajustados en junio y medidos en junio | Se marcó como riesgo: BL1/BL2 eran optimistas (L8). Después: pesos fijos de antemano | L8, L57 |
| Darle a una red la predicción de una ridge ajustada en las mismas horas | Predicciones *out-of-fold*: la ridge de cada bloque de fechas se ajusta sin ese bloque | T23, L53 |
| Análogos que buscan en días que no son anteriores al fold | El archivo `AnEnR_vm_val.npy` no limitaba la búsqueda a días anteriores y daba +0.073 en mayo, increíble; solo vale la versión "hacia adelante" (`vmfwd`, análogos de febrero a abril) | T28 §3, L57 |
| ¿La sample submission trae información del test? | Se comprobó: es la climatología de entrenamiento por hora (diferencia media 0.0025, redondeo). Sin fuga | T28 §1 |

Otra señal de fuga sutil: en T31 la base *out-of-fold* era "más fácil" en entrenamiento que en validación, y la red
aprendió a confiar en ella de más (L70). Cuando un resultado es demasiado bueno, primero busca la fuga.

**No es fuga, pero es parecido: revisar la orientación de los datos.** El GFS tiene la fila 0 al norte y el WRF al sur
(README). Lo comprobamos con el relieve: la correlación entre la temperatura media del WRF y la altura es −0.934 con
la orientación correcta y −0.038 si la volteas (L11).

### 2.3 Validación cruzada frente a pesos fijos pre-registrados

Para mezclar modelos hay que elegir pesos. Dos formas:

- **Validación cruzada de pesos** (*cross-fitting*): eliges los pesos en mayo y los mides en junio, y al revés
  (`train/exp/t25/fitter.py`, docstring). Es honesta, pero tiene un problema: si los dos meses quieren pesos distintos,
  castiga a cualquier modelo nuevo. LightGBM quería peso 0.61 en mayo y 0.25 en junio, y fallaba la regla (L57).
- **Pesos fijos pre-registrados**: escribes los pesos **antes** de medir (por ejemplo, "0.70 U-Nets + 0.20 ridge +
  0.10 LightGBM") y los mides en los dos folds sin tocarlos. Desde L57 juzgamos así, más el bootstrap por días.

"Pre-registrado" significa que la regla se fija antes de ver el resultado, como en un ensayo clínico. Así no puedes
acomodar los números después.

### 2.4 El ruido: semillas y bootstrap por días

Una diferencia de +0.002 puede ser real o suerte. Dos fuentes de ruido:

- **Semillas**: ±0.004 entre semillas de la misma U-Net (L8). Por eso las pruebas de redes se hacen con 2 semillas
  por fold y la barra es +0.003.
- **Días**: junio tiene 29 días útiles. Si un modelo gana mucho en 3 días raros, el promedio engaña.

El **bootstrap por días** (`train/exp/t25/fitter.py:107`, `paired_day_bootstrap`) mide eso. Repite miles de veces:
toma 10 días al azar, calcula la diferencia de score entre el modelo nuevo y el de referencia en esos días. De las
miles de diferencias sacas:

- **p05**: el percentil 5. Si es positivo, en el 95 % de los sorteos el modelo nuevo gana.
- **P(diff > 0)**: la fracción de sorteos en que gana.

Ejemplo: el modelo de 00 UTC ganó +0.00282 en V1 con una desviación de bootstrap de 0.00027 y P > 0 = 1 (L56). El zoo
ganó +0.0099 en V1 con p05 +0.0044 (L62). ¿Por qué 10 días? Porque el LB público tiene más o menos 10 días (2.5).

### 2.5 LB público y privado: por qué no ajustar al público

Datos de la competencia (L35):

- El LB **público** usa ~30 % de los días del test (~10 días); el **privado** usa el otro ~70 %, por días completos.
- **Al final decide el privado**, con 2 submissions que eliges tú.
- Hay 10 envíos por día UTC (S8).

Con solo ~10 días, diferencias de 0.01–0.02 entre equipos pueden ser ruido de qué días tocaron (L35). Si eliges tu
modelo por el LB público, estás ajustando 10 días: es sobreajuste a la evaluación.

Lo vimos en vivo:

- Encogimiento del viento hacia el GFS: α = 0.8 dio 0.49393 y α = 0.6 dio 0.48257, ambos peores que 0.49643 (L24).
- C7, corregir la deriva del viento de junio a julio: 0.49550, −0.0010 (L30).
- El peso de la ridge en el LB público forma una parábola con vértice en w ≈ 0.17 (L54, E6). Probar más pesos ahí
  era gastar envíos en ruido, así que paramos tras C11c (L48).

**Cómo elegimos.** Cada candidato se valida en V1 y VM; solo se envía lo que pasa. El LB público sirve para confirmar
que la validación transfiere: C13h ganó +0.0025 en el LB y su validación prometía +0.0028 / +0.0024 (L59). La
relación validación → público fue de 0.8–0.9 (T39).

### 2.6 La regla de bolsillo que usamos

1. Una hipótesis con fuente (paper, dato, diagnóstico).
2. Configuración y barra escritas antes de correr (por ejemplo, "≥ +0.003 en V1 y VM con 2 semillas").
3. Medir en los dos folds contra la referencia actual, con bootstrap.
4. Si pasa, entrenar con todos los datos, construir el CSV y recién ahí gastar un envío.
5. Anotar el resultado en el Log, gane o pierda.

---

## 3. El problema

### 3.1 GFS, WRF y downscaling

- **GFS** es el modelo global de la NOAA. Aquí viene en una grilla de 0.25° (~27 km): 17 × 13 celdas sobre Áncash,
  con humedad relativa (RH, %), temperatura (T, K) y viento (U hacia el este y V hacia el norte, m/s).
- **WRF** es un modelo regional que simula la atmósfera a 3 km usando el GFS como condición inicial y de borde. Es caro
  de correr. La data trae 70 × 35 = 2450 píxeles.
- **Downscaling** (reducción de escala) es pasar de la grilla gruesa a la fina. Aquí es **emular el WRF**: aprender
  la función GFS → WRF para no tener que correrlo.

La tesis de referencia (Carhuancho et al. 2025) corrió el WRF con dominios de 15 km y 3 km, física por defecto, con
el GFS como condiciones iniciales y de borde (L20); su mejor ConvLSTM equivale a ≈ 0.43 en nuestra métrica (L21).

Una celda de 27 km mezcla nevados de 6000 m con valles de 3000 m (`docs/INVESTIGACION.md` §3). El WRF a 3 km ve esos
valles; el GFS no. Esa es la información que hay que inventar a partir del relieve y de los patrones aprendidos.

**Datos y convenciones** (README):

| Archivo | Contenido |
|---|---|
| `train.npz` | `X` (2935, 17, 13, 4), `Y` (2935, 70, 35, 4), `times` del 18 feb al 30 jun 2024 (faltan 11 días, L29) |
| `test.npz` | `X` (792, 17, 13, 4), `times` del 2 jul al 4 ago 2024 (33 días, L29) |
| `static.npz` | `dem` (70, 35) en metros y las coordenadas de las dos grillas |

Horas en UTC (Perú = UTC − 5). GFS fila 0 = norte; WRF fila 0 = sur.

### 3.2 Predecir el residuo, no el campo

La idea más útil del proyecto: **no pidas al modelo que prediga la temperatura, pídele que corrija algo que ya es
bueno.**

1. Interpola el GFS a la grilla fina (`train/common.py:74`, bilineal).
2. Súmale el error medio de cada hora y píxel en el entrenamiento: esa es la **base** (`unet.py:138-139`).
3. El modelo predice solo `Y − base`, el **residuo**.

| Modelo (V1) | Score | Fuente |
|---|---|---|
| Climatología | 0.078 | L3 |
| GFS interpolado | −0.128 | L3 |
| GFS + sesgo por hora y píxel | 0.304 | L3 |
| Ridge por píxel (MOS clásico) | 0.334 | L3 |
| U-Net residual sobre la climatología (como el starter) | 0.3875 | U2 |
| **U-Net residual sobre GFS + sesgo** | **0.4556** | U1 |

La misma red pasa de 0.3875 a 0.4556 solo por cambiar la base (U1 contra U2). La literatura dice lo mismo (Höhlein
2020; Serifi 2021, −58 a −64 % de MSE con residuo sobre la interpolación; plan R1).

Además, la última capa de la U-Net empieza en cero (`unet.py:405`): al inicio la red predice exactamente la base y solo
aprende correcciones.

### 3.3 El cambio de estación

El entrenamiento es de febrero a junio (estación húmeda) y el test de julio a agosto (estación seca). La humedad media
del GFS en el dominio baja de 73.5 % en mayo a 66.1 % en junio y 60.0 % en el test; el viento U se hace más negativo
(−0.30, −0.37, −0.87) (L29). Por eso:

- no usamos el día del año como entrada (obligaría a extrapolar; `docs/INVESTIGACION.md` §2);
- validamos en junio, el mes más parecido;
- todas las correcciones "baratas" de la deriva (sesgo de los últimos días, tendencia, sesgo de mayo) perdieron en V1
  (L29, L30).

### 3.4 El arranque en frío del WRF a las 00 UTC

**Cómo lo descubrimos.** En L17 un agente de análisis forense de datos midió cuánto cambia el WRF de una hora a la
siguiente. Casi siempre es poco, pero al pasar a las 00 y 01 UTC el cambio salta: RH 12.1 y 8.4 contra 3–5 en las otras
horas; T 2.21 y 2.27 K contra 0.4–1.5 K. El GFS, en cambio, es continuo (T 0.80 y 0.39 K). Algo "reinicia" el WRF a esa
hora.

**Qué significa.** El WRF no es una corrida continua: es una serie de corridas independientes de 24 h, cada una
arranca a las 00 UTC desde el GFS (L21, confirmado en la tesis: `run_hours=24`, `start_hour=00`, `restart=.false.`).
Entonces el campo de las 00 UTC **es la condición inicial**: casi una función del GFS de ese instante (L54, E1). En
las horas siguientes el WRF desarrolla sus propios detalles y se aleja del GFS; la diferencia se satura unas 6 h
después (L54).

**Qué hicimos.** Primero, una corrección lineal del viento a las 00 UTC (C1, L28). Luego, en T25, un modelo propio para
esa hora: una ridge por píxel ajustada **solo** con los frames de las 00 UTC, con las 4 variables del GFS interpoladas y
las 3 × 3 celdas GFS de la misma variable, sin lags (`train/exp/t25/h00.py:54`). A las 00 UTC la predicción final es:

```
final = α · modelo00 + (1 − α) · mezcla,     α ≈ (RH 0.56, T 0.97, U 0.97, V 0.96)   (L56)
```

**Cuánto valió.** +0.00282 en V1 y +0.00236 en VM, todos los días de validación mejores (L56). En el LB público,
C13h subió +0.0025 (de 0.50004 a 0.50251, L59), igual que la validación. Por qué tanto con una sola hora de ocho: antes
la mezcla dañaba las 00 UTC (la ridge FBn3 tenía error T de 0.88 a esa hora, contra 0.15 de las U-Nets, L54), y
ahora el error a las 00 UTC es solo 0.1–4 % del error cuadrático de cada variable (T28 §1).

**La lección.** El mayor salto barato no vino de un modelo más grande sino de **entender cómo se generaron los datos**.

### 3.5 Dónde está el error

El error normalizado del ensamble en V1 crece con las horas desde el arranque: 0.153 a las 00 UTC, 0.37 a las 01,
0.51 a las 03, ~0.60 entre las 08 y las 12 (L17). Luego se vio que se satura hacia las 03 UTC y sigue el ciclo diario
(T28 §3). La celda peor es V a las 21 UTC (19–23 % del error cuadrático de V, T28).

Por variable, la estimación de r en el test para ens20 fue RH 0.295, T 0.455, U 0.658, V 0.745 (L19). El viento
concentra la mayor parte del error que queda.

---

## 4. Nuestro camino, en orden y con números

Resumen en una tabla (LB público):

| Envío | Qué es | LB público | Fuente |
|---|---|---|---|
| lgbm_v1 | Primer envío, LightGBM | 0.33540 | tabla de envíos |
| blend1 | U-Net + LightGBM | 0.48680 | tabla de envíos |
| ens20 | 20 U-Nets, pesos iguales | 0.49643 | L24 |
| C1 | ens20 + corrección del viento a las 00 UTC | 0.49650 | L28 |
| C10 | C1 + proyección PCA | 0.49673 | L37 |
| C11b | ens + 0.20 ridge FBn3 | 0.50004 | L47 |
| C13h | C11b + modelo de 00 UTC | 0.50251 | L59 |
| C13a | ens + 0.20 AnEnR | 0.50364 | L59 |
| C14b | 0.70 ens + 0.20 AnEnR + 0.10 LGBr + 00 UTC | 0.50671 | L60 |
| C15a | 0.60 ens + 0.40 zoo8 + 00 UTC | 0.51077 | L64 |
| **C15c** | **0.55 ens + 0.35 zoo8 + 0.10 LGBr + 00 UTC** | **0.51103** | L74 |

Del primer envío al mejor: +0.176. Del ensamble de redes (0.49643) al mejor: +0.0146, casi todo con modelos lineales.

### 4.1 Baselines: el piso que hay que superar

Antes de cualquier red, cuatro baselines en junio (L3): climatología 0.078, GFS interpolado −0.128, GFS + sesgo 0.304,
ridge por píxel (MOS) 0.334. Sirven para tres cosas: saber si el código de la métrica está bien, tener un piso, y
detectar errores (si tu red saca menos que 0.304, algo está roto).

El primer envío (LightGBM, 0.33540) enseñó que reentrenar con todos los datos (incluido junio) vale mucho: el mismo
modelo reentrenado subió a 0.42941 (tabla de envíos).

### 4.2 La U-Net residual

**Arquitectura** (`train/exp/unet.py:390`):

- entrada fina (70 × 35): el GFS interpolado y normalizado con lags −2 … +2 h, el canal de sesgo, el relieve (altura,
  pendientes, curvatura, anomalía de altura, latitud y longitud, `unet.py:218-228`), y la hora como seno y coseno;
- una rama gruesa que procesa el GFS en su grilla de 17 × 13 y la lleva a la fina con `grid_sample`;
- un "embedding" aprendido por píxel (8 canales libres que la red usa como quiera);
- una U-Net de 3 niveles: baja la resolución para ver contexto y la vuelve a subir con conexiones de salto;
- salida: 4 residuos divididos por C.

**Pruebas** (tabla de experimentos y L13, L15, L22, L33, L39). Casi todas neutras o peores:

| Prueba | V1 | Lectura |
|---|---|---|
| Base (B_lag5_bias, ancho 48) | 0.4556 | referencia de la época |
| Más lags (−4 … +4) | 0.4542 | sin ganancia |
| Ancho 64 | 0.4629 | pequeña ganancia: es el ancho de casi todos los miembros finales |
| 80 épocas | 0.4350 | sobreajuste |
| Canales de viento según el terreno | 0.4557 | sin ganancia |
| Pesos por cambio de distribución | 0.4415 | peor (L13) |
| Viento en el marco del GFS | 0.4508 | peor (L13) |
| Variantes físicas (thermo, hdiff, doury, nolearned) | 0.4598–0.4634 | ninguna supera el ruido sola, pero dan diversidad (L15) |
| ConvLSTM | 0.4623 | ≈ +0.002, dentro del ruido (L22) |
| Contexto de la corrida del WRF (`--runctx`) | 0.4615 / 0.4589 | rechazado (L18) |
| Embedding de la hora (FiLM) | +0.0010 | no pasa la barra (L39) |

Lección: con ~120 días de datos, la arquitectura llega pronto a su techo. Lo que sí sirvió fueron las variantes como
**fuente de diversidad** para el ensamble.

### 4.3 Pseudo-etiquetas y destilación

**Pseudo-etiqueta**: usar la predicción de un modelo fuerte (el "maestro") como si fuera la verdad en datos sin
etiqueta (aquí, las horas de validación o de test) y entrenar otro modelo (el "alumno") con eso.

Resultados: un alumno sacó 0.4691, contra 0.4633 y 0.4579 de dos semillas sin pseudo-etiquetas: unos +0.008 (L12). Pero el
maestro era el promedio de 8 modelos (0.4722) y el promedio de 4 alumnos (0.4704) no lo superó (L14). Es decir, la
pseudo-etiqueta funciona como **destilación**: mete casi todo el ensamble en un solo modelo. Agregar alumnos al
ensamble bajó V1 un poco (−0.0002 a −0.0003) y se descartó (L28). Quedaron como opción para el producto: un solo
archivo de pesos casi tan bueno como el ensamble (L14).

### 4.4 El ensamble de 20

Con la curva de L15 (meseta desde ~12 miembros) y la regla de diversidad, armamos 20 U-Nets con todos los datos:
5 semillas de la base de ancho 64, variantes de tasa de aprendizaje, ancho 48, las variantes físicas y de pérdida (L16).
Cada una tarda 6–8 min en una T4. Envío ens20: **0.49643**, puesto 16 de 34 (L24).

Después, pequeños retoques: la corrección del viento a las 00 UTC (C1, 0.49650, +0.00007, ruido; L28) y proyectar las
salidas sobre las 75 componentes principales de los campos WRF de entrenamiento (C10, 0.49673, L37). La conclusión de
L28 fue: los retoques chicos se agotaron, hace falta una palanca diez veces mayor.

### 4.5 La ridge con vecindad 3 × 3 (FBn3)

La pista vino de la literatura (Knyazhitskiy 2026, plan R3 en L35): un modelo lineal por píxel que use **todas** las
variables juntas, no cada variable por separado. FBn3 (`train/exp/fam2/fam_b.py`) usa, en cada píxel:

- las 4 variables del GFS interpolado con lags −2 … +2;
- 3 armónicos de la hora del día;
- las 4 variables en las 3 × 3 celdas GFS vecinas con lags −1, 0, +1;
- objetivo: `Y − GFS interpolado`; λ elegido dentro del entrenamiento del fold.

Sola es peor que las redes (V1 0.406, VM 0.393), pero mezclada con el ensamble suma +0.0039 en V1 y +0.0099 en VM
(L38). En el LB, C11b (peso 0.20) sacó **0.50004**, +0.0033 sobre C10: nuestro primer salto real (L47). Fue la prueba
de la sección 1.9: una familia distinta, aunque peor sola, aporta más que otra red.

### 4.6 El modelo de 00 UTC

Ya explicado en la sección 3.4: +0.0028 / +0.0024 en validación, +0.0025 en el LB (C13h, 0.50251, L56, L59).

### 4.7 LightGBM y análogos

En la sesión siguiente probamos tres caminos en paralelo (L50, L52):

- **Análogos (AnEnR)**: FBn3 más el error medio que tuvo FBn3 en los días pasados más parecidos. Reemplazando a FBn3
  en la mezcla: +0.00267 V1 / +0.00298 VM (L57). C13a: **0.50364** (L59).
- **LightGBM (LGBr)**: un LightGBM con 140 variables que corrige a FBn3 (*out-of-fold*) usando la vecindad 3 × 3 del
  GFS, el terreno y la hora; 6.4 h de CPU en Kaggle. Solo: V1 0.4467 / VM 0.4354 (L57). C13b: 0.50175 (L59).
- **Pesos por hora × variable**: absorbidos por el ajustador de T25 (L54).

La combinación con pesos fijos C14b (0.70 ens + 0.20 AnEnR + 0.10 LGBr + 00 UTC) sacó **0.50671** (L60).

### 4.8 El zoológico de ridges por hora y por qué funcionó

En T28 le pedimos a Fable 5.2 una investigación profunda (L62, `train/exp/t28/REPORT.md`). Encontró una palanca de
+0.010 que solo necesitaba CPU: el **zoo**.

**Qué es** (`train/exp/t29/zoo.py:87`, `member`):

1. **Grupos.** Cada píxel WRF se asigna a su celda GFS más cercana. Los píxeles de la misma celda (40 grupos) comparten
   la matriz de variables. Eso lo hace rápido.
2. **Variables.** Las 4 variables del GFS en las 3 × 3 (o 5 × 5) celdas alrededor, en cada lag.
3. **Una ridge por hora evaluada.** Para la hora h (00, 03, …, 21 UTC) se ajusta una ridge con todas las horas de
   entrenamiento, pero con peso gaussiano según la distancia a h: `peso = exp(−½ (dh/sig)²)` (`zoo.py:108-109`). Las
   horas cercanas pesan más. Algunos miembros además pesan más los últimos 30 días: `exp(−edad/30)`.
4. **Siete variantes** (`zoo.py:37-43`): sig de 1 o 2 h, λ de 0.03 o 0.1, vecindad 5 × 5, recencia de 30 días, lags
   hasta ±6 h, solo lag 0, y una ridge global para todas las horas. Más FBn3: ocho miembros.
5. **zoo8** = promedio simple de los ocho.

**Resultados.** 0.60 ens + 0.40 zoo8 + 00 UTC frente a C13h: +0.0099 V1 (p05 +0.0044) y +0.0126 VM (p05 +0.0060),
positivo en cada bloque de 5 días (L62). El port al repositorio reprodujo los miembros hasta el redondeo de float16
(L63). En el LB,
C15a sacó **0.51077** (puesto 5), lo que Fable había estimado (≈ 0.510) (L64). Con 0.10 de LightGBM, C15c sacó
**0.51103**, nuestro mejor (L74).

**Por qué funcionó.**

- **Pendientes por hora.** FBn3 tenía una sola pendiente para las 24 horas y solo 3 armónicos. Pero la relación entre
  el GFS y el WRF cambia con la hora (la brisa de valle de la tarde no es la de la noche, plan R20). Una ecuación por
  hora es práctica clásica de MOS (T28 §4).
- **Promedio de variantes.** Cada miembro solo no es mejor que FBn3 (0.37–0.42 en V1), pero sus errores difieren entre
  sí. El promedio, zoo8, saca 0.4359 en V1 (T28).
- **Más peso lineal.** Con el zoo, el peso óptimo de la parte lineal subió de 0.20 a 0.40–0.50 (T28 §3).
- **Errores distintos a las redes.** Correlación 0.89–0.92 con el ensamble (T39): lo bastante baja para que el promedio
  ayude.

Este resultado refutó dos conclusiones anteriores del Log: que la familia ridge estaba agotada (L49, L50) y que el error
restante era caos imposible de modelar (L17, L18). Lección: **"no encontré nada" no es lo mismo que "no hay nada"**.

### 4.9 Lo que falló y qué enseñó

| Tarea | Idea | Resultado | Lección |
|---|---|---|---|
| T10 | SWA, EMA distintas, red más ancha | SWA −0.0253 V1; ancho 96 +0.0026 / +0.0002 (L33) | El EMA 0.999 ya era un óptimo fino |
| T14 | Embedding de la hora, sesgo con validación cruzada, más lags hacia adelante | Ninguno pasa; xbias con signos opuestos entre folds (L39) | Ganar en un fold no basta |
| T23 | Dar a la U-Net la predicción de la ridge como entrada | −0.0045 V1 / −0.0088 VM frente a mezclar (L53) | **Mezclar le gana a alimentar** |
| T30 | Componentes principales de todo el dominio en el zoo; contexto del día entero | +0.00026 / −0.00048; el contexto no suma sobre zoo8 (L69) | Más variables con ~100 días sobreajustan |
| T31 | U-Net que corrige al zoo | −0.0361 V1 / −0.0072 VM (L70) | La base *out-of-fold* es más fácil al entrenar que al validar |
| T37 | 12 miembros nuevos del zoo (7 × 7, recencia, punto de rocío, terreno, historia) | Mejor: +0.00052 / −0.00005; todos juntos +0.00037 / −0.00024 (L76) | El zoo está saturado |
| T38 | *Stacking*: U-Nets *out-of-fold* y una ridge por hora encima | −0.0037 V1 / +0.0020 VM (L76) | Las filas *out-of-fold* interpolan; el mes de validación extrapola |

Antes también fallaron: los pesos por cambio de distribución (0.4415, L13), el suavizado temporal de las salidas
(0.4742 → 0.4718, L17), el encogimiento del viento (L24) y la deriva del viento de C7 (L30). Cada fallo quedó en el Log
con su número, y eso evitó repetirlos.

### 4.10 Dónde está el error que queda y por qué 0.52 es difícil

Lo que dicen los dos reportes de Fable:

- **El viento.** ~70 % de la varianza del error de U y V está a escalas menores de 30 km y la mitad bajo 15 km. A esas
  escalas, la anomalía del propio WRF casi no persiste (autocorrelación 0.44 a 3 h y 0.18 a 24 h en V1, U). Las dos
  familias fallan los mismos días (correlación 0.89–0.92) (T39).
- **RH y T.** Una parte grande es de escala grande y persistente (bloques de 30 km y media del dominio: 43–58 % del
  error), como si hubiera un estado oculto que el GFS de superficie no muestra: viento en altura, humedad del suelo
  (T28, T39). Esos datos no están en la competencia, y la regla 7c prohíbe usar otros (L54, E2).
- **La deriva de la estación.** El error medio del periodo es 11–17 % del error cuadrático en junio y 23–38 % en mayo,
  y nada sin etiquetas lo predice (T39).
- **Tamaño de muestra.** La muestra efectiva son unos 100 días recientes: la mitad antigua de los días sola saca 0.088
  en V1 contra 0.356 de la mitad reciente (T39). Por eso lo no lineal y lo que mira todo el dominio sobreajusta.

Para llegar a 0.52 hacía falta bajar ~4.7 % el RMSE relativo (L35). Ninguna palanca medida lo da: la mejor medida,
C17b, vale +0.0014 / +0.0036 en validación y ~+0.001 esperado en el público; las chances de 0.52 son ~10 % (T39).
El techo no se debe a falta de esfuerzo: sale de cuánta información trae la entrada.

---

## 5. Ingeniería

### 5.1 Reproducibilidad

El jurado puede pedir reproducir la solución (bases 7d, L54 E2) y la reproducibilidad vale 10 de 100 puntos (L54).
Lo que hicimos:

- **Semillas fijas.** `torch.manual_seed(a.seed); np.random.seed(a.seed)` (`unet.py:66`); cada miembro guarda su
  semilla en `models/manifest.json`.
- **Un notebook que se genera con código.** `train/nb/make_notebook.py` escribe `train/submission_notebook.ipynb`, con
  `MODE` (`predict` o `train`) y `TARGET` (`C15a`, `C10`, `C1`) en la primera celda (`make_notebook.py:57-58`). El
  notebook no tiene código propio: llama a los mismos scripts de los experimentos.
- **Pesos fuera de git.** Las 20 U-Nets en fp16 pesan ~280 MB (L32), más que el límite de GitHub. Están en el dataset
  **privado** de Kaggle `bh-weights` (L40). El notebook verifica el sha256 de cada archivo.
- **Reajuste determinista en vez de guardar.** Las ridges no tienen azar, así que el notebook las vuelve a ajustar con
  la data oficial (~11 min en 1 hilo, 2.2 GB) en vez de guardar 424 MB de coeficientes (L63). Diferencia contra lo
  guardado: 0.0 (L65).
- **Comprobación.** El modo `predict` en un kernel de CPU de Kaggle tardó 24.5 min y reprodujo C15a.csv con diferencia
  máxima RH 0.010, T 0.016, U 0.003, V 0.002: un paso de float16 (L67).
- **Cuidado con la GPU.** Reentrenar en GPU no da bits idénticos: el modo `train` difiere de C1 en promedio 0.30 de RH
  por el no determinismo de la GPU, con las mismas medias (L32). Por eso el modo por defecto es `predict`.

### 5.2 Cómputo

| Lección | Qué pasó |
|---|---|
| No entrenes en la laptop | La primera corrida local se quedó sin memoria (7.5 GB de RAM) y cerró las terminales del usuario (L3) |
| Kaggle y Colab como máquinas | Kernels privados de Kaggle con la data ya montada (L7); Colab T4 para las U-Nets (L39, L53) |
| CPU sirve para mucho | El zoo, LightGBM y los análogos corrieron en CPU (L57, L63); predecir no necesita GPU (L66) |
| Las colas existen | Un kernel de GPU quedó en cola de 11:25 a 14:45 UTC; la versión de CPU corrió sin esperar (L66) |
| Limpia el temporal | `/tmp` vivía en RAM (3.7 GB) y se llenó con descargas (L23); los scripts ahora borran lo suyo |

### 5.3 Cómo se envía

- Hasta 10 envíos por día UTC, que se reinician a las 19:00 de Perú (S8). Planificarlos fue parte del trabajo (L48).
- El CSV pesa 27 MB y la subida desde la PC iba a ~40–60 kB/s: los envíos fallaban por tiempo (L46). **Comprimido en
  zip** (8.7–9.1 MB) entró al primer intento (L47).
- Solo el coordinador envía; los agentes preparan CSV con sus puntajes de validación (L27).

### 5.4 Organización del trabajo

- **ODD** (el archivo `odd/tasks/model-iteration.md`): **Specs** con las palabras exactas del usuario (S#), **Tasks**
  con lo que se va a hacer (T#) y **Log** con lo que pasó (L#), con números, fechas y commits.
- **Superficies separadas.** Cuando corrían varios agentes a la vez, cada uno tenía sus carpetas (por ejemplo
  `train/exp/t22a/**` y `train/exp/t22b/**`), sin tocarse (L52).
- **Opciones opcionales.** Los cambios a `unet.py` se agregan como banderas apagadas por defecto, y se prueba que el
  camino por defecto sigue idéntico bit a bit (L33, L39, L53, L70).
- **Abogado del diablo.** Una revisión independiente encontró un bug real (`--pseudo-weight` sobrescrito) y marcó
  riesgos (L8).
- **Commits por unidad de trabajo**, citados en la tabla de tareas.

---

## 6. Del modelo al producto: Nina Alerta

La rúbrica da 35 de 100 puntos al Kaggle (proporcional al puntaje privado), 45 al producto, 10 a la
reproducibilidad y 10 al video (L54, E2). +0.001 en el privado son ~0.07 puntos (T39). El producto pesa más.

**El motor** (`app/engine/`, L71, L73):

```
GFS en vivo (Open-Meteo, caché 3 h) → 20 U-Nets + ridge GLtau30 + modelo de 00 UTC → RH, T, U, V a 3 km por hora
  → niveles 0–3 de cuatro peligros por celda y hora → 17 lugares → JSON para la web + boletines en español
```

- **Por qué GLtau30 y no zoo8.** El zoo completo solo tiene coeficientes para las 8 horas evaluadas y pesaría ~424 MB.
  El producto usa GLtau30, el miembro del zoo que sirve a todas las horas (7 MB). Brecha contra C15a: −0.0051 en V1 y
  +0.0003 en VM (L73; `app/engine/README.md`).
- **Peligros** (`config.PELIGROS`): helada (T ≤ 2, ≤ 0, ≤ −3 °C), incendio (combinaciones de HR < 40/30 % y viento),
  viento fuerte (escala de Beaufort, 8 / 10.8 / 13.9 m/s) y aire muy seco (HR < 40, 30, 20 %). Varios umbrales son
  provisionales y hay que calibrarlos con SENAMHI y con la gente de la zona (`app/engine/README.md`).
- **Tiempo.** Una corrida con GFS en vivo tarda 2 min 40 s en una CPU de 4 núcleos, con 0.65 GB de memoria pico.

**La web y los avisos por SMS** (L73, L74): una web estática con vista de productor y vista de autoridad (mapa de 3 km, deslizador
de 72 h), servida por un Worker de Cloudflare con una API (`/api/pronostico`, `/api/boletines`). El motor corre en
una PC siempre encendida, con un temporizador 4 veces al día, y publica el JSON en el Worker. El bot de Telegram
que se planeó al inicio se reemplazó por avisos por SMS: cada mañana el Worker manda un SMS a los suscriptores
que tienen peligro en su lugar o en su celda de 3 km. Los SMS salen por SMSGate (gratis, con un celular
Android con chip peruano) o por Twilio (no necesita celular), con textbee como alternativa; sin credenciales de ningún
proveedor el Worker usa un enviador simulado que registra cada mensaje
(`cloudflare/src/sms.ts`).

El modelo que va al usuario es **el mismo** que compite en Kaggle, alimentado con GFS actual. El GFS en vivo se usa
solo en el producto; para entrenar se usó solo la data oficial.

---

## 7. Glosario

| Término | Significado |
|---|---|
| AdamW | Optimizador de gradiente con paso adaptativo y weight decay |
| Análogo (AnEn) | Predicción basada en días pasados con una situación parecida |
| Arranque en frío | Iniciar una simulación desde cero; el WRF lo hace cada día a las 00 UTC |
| Backpropagation | Cálculo del gradiente aplicando la regla de la cadena hacia atrás |
| Base | Predicción simple que el modelo corrige (aquí, GFS interpolado + sesgo) |
| Bootstrap por días | Remuestrear días para ver cuánto varía una diferencia de puntaje |
| C (constantes) | RMSE de la climatología por variable; normalizan la métrica |
| Climatología | El promedio histórico por hora; predicción de referencia |
| Destilación | Entrenar un modelo para imitar a un ensamble |
| Downscaling | Pasar de una grilla gruesa a una fina |
| EMA | Promedio móvil exponencial de los pesos durante el entrenamiento |
| Ensamble | Promedio (o mezcla) de varios modelos |
| Época | Una pasada por todo el entrenamiento |
| Fold | Partición entrenamiento / validación; aquí V1 (junio) y VM (mayo) |
| Fuga (leakage) | Uso accidental de información que no existiría al predecir |
| GFS | Modelo global de pronóstico; aquí a 0.25° (~27 km) |
| Gradiente | Dirección en que la pérdida crece más; se camina al revés |
| Lag | La misma variable unas horas antes (−) o después (+) |
| LB público / privado | Las dos partes del test en Kaggle (~30 % y ~70 % de los días) |
| LightGBM | Librería de árboles con boosting |
| Lote (batch) | Grupo de ejemplos de un paso de entrenamiento |
| MOS | *Model Output Statistics*: corrección estadística de un modelo físico, clásica en meteorología |
| *Out-of-fold* | Predicción de un modelo que no vio esas filas al entrenar |
| p05 | Percentil 5 del bootstrap: si es > 0, la ganancia es robusta |
| Pérdida | Lo que el entrenamiento minimiza |
| Pre-registrar | Fijar la regla o los pesos antes de ver el resultado |
| Pseudo-etiqueta | Predicción usada como si fuera la verdad |
| r | RMSE / C de una variable |
| Regularización | Trabas para que el modelo no memorice |
| Residuo | Diferencia entre la verdad y la base; lo que el modelo aprende |
| Ridge | Regresión lineal con penalización L2 |
| RMSE | Raíz del error cuadrático medio |
| Semilla | Número que fija el azar de un entrenamiento |
| Sobreajuste | Aprender el ruido del entrenamiento y fallar en datos nuevos |
| Stacking | Entrenar un modelo que combina las predicciones de otros |
| Tasa de aprendizaje | Tamaño de cada paso de gradiente |
| U-Net | Red convolucional que baja y sube la resolución con conexiones de salto |
| UTC | Hora universal; Perú es UTC − 5 |
| WRF | Modelo regional que simula la atmósfera a alta resolución |
| Zoo | Nuestro conjunto de 8 ridges por hora promediadas (zoo8) |

---

## 8. Ejercicios prácticos con soluciones guía

Todos corren con la data oficial en `data/` y el `.venv` del repositorio, desde la raíz, en CPU. Usan menos de 1 GB de
RAM y unos segundos o minutos. Guarda tus scripts fuera del repositorio (por ejemplo en una carpeta de `mktemp -d`).

### Ejercicio 1 · La métrica a mano

**Enunciado.** Un modelo tiene RMSE = (RH 9.00, T 0.91, U 1.62, V 1.49). (a) Calcula su score a mano. (b) ¿Qué
variable conviene mejorar? (c) ¿Cuánto sube el score si bajas 0.1 m/s el RMSE de V? ¿Y si bajas 0.1 % el de RH?

**Solución guía.**

(a) Sección 1.3: r = (0.355, 0.441, 0.605, 0.714), score = 0.471 (el Log da 0.4713 para BL2). Compruébalo:

```python
import sys; sys.path.insert(0, "train")
import numpy as np
from common import C
r = np.array([9.00, 0.91, 1.62, 1.49]) / C
print(r.round(3), 1 - r.mean())
```

(b) V, porque tiene el r más alto, pero mira (c).

(c) Cada unidad de RMSE de la variable v mueve el score en `1 / (4 · C_v)`. V: 0.1 / (4 · 2.0876) = +0.012. RH:
0.1 / (4 · 25.36) = +0.001. Una décima de m/s en V vale doce veces más que una décima de % en RH. Pero ojo: la
pregunta útil es qué error es **reducible**, y la sección 4.10 muestra que gran parte del error de viento no lo es.

### Ejercicio 2 · Baselines y la importancia de la base

**Enunciado.** Reproduce dos números de L3 en V1: GFS interpolado (−0.128) y GFS + sesgo por hora y píxel (0.304).

**Solución guía.**

```python
import sys; sys.path.insert(0, "train")
import numpy as np
from common import load, splits, gfs_to_wrf, score, hours
d = load()
G = gfs_to_wrf(d["Xtr"], d); Y = d["Ytr"]; t = d["ttr"]; h = hours(t)
tr, va = splits(t)["V1"]
print("GFS interpolado", score(G[va], Y[va], t[va]))
corr = np.stack([(Y - G)[tr & (h == k)].mean(0) for k in range(24)])   # solo filas de entrenamiento
B = G + corr[h]
print("GFS + sesgo", score(B[va], Y[va], t[va]))
```

Debe dar −0.128 y 0.304; los RMSE del segundo deben coincidir con B1 de la tabla de experimentos (14.04, 1.31, 1.98,
1.79). Preguntas para pensar: ¿por qué T mejora tanto con el sesgo? (pista: el relieve; la celda GFS
tiene otra altura que el píxel). ¿Qué pasaría si calcularas `corr` con todas las filas, incluidas las de junio? (sería
fuga: el sesgo conocería la validación).

### Ejercicio 3 · Una ridge por píxel con nuestro código

**Enunciado.** (a) Escribe una ridge para un solo píxel y una variable, con la fórmula de la sección 1.7, que prediga
el residuo sobre `B`. (b) Entrena un miembro del zoo con `train/exp/t29/zoo.py` y mide su score en V1.

**Solución guía (a).** Siguiendo con las variables del ejercicio 2:

```python
from common import scored
i, j, v = 35, 17, 1                                   # píxel (fila, columna) y variable (1 = T)
A = G[:, i, j, :]                                     # las 4 variables del GFS interpolado en el píxel
y = (Y - B)[:, i, j, v]                               # residuo sobre la base
mu, sd = A[tr].mean(0), A[tr].std(0) + 1e-6           # estandarizar con el entrenamiento
Z = (A - mu) / sd; ym = y[tr].mean()
lam = 0.01 * tr.sum()                                 # λ · n, como en h00.py
w = np.linalg.solve(Z[tr].T @ Z[tr] + lam * np.eye(4), Z[tr].T @ (y[tr] - ym))
pred = B[:, i, j, v] + ym + Z @ w
m = va & scored(t)
rmse = lambda p: np.sqrt(((p[m] - Y[m, i, j, v]) ** 2).mean())
print("base", rmse(B[:, i, j, v]), "ridge", rmse(pred))
```

Prueba varios píxeles y variables: verás que en unos la ridge gana a la base y en otros no. Un píxel solo es ruidoso;
por eso se juzga con todo el campo y con dos folds. Luego agrega lags (con `common.lag_index`) y las celdas vecinas:
así llegas a FBn3 (`train/exp/fam2/fam_b.py`).

**Solución guía (b).**

```python
import sys; sys.path[:0] = ["train", "train/exp/t29"]
from zoo import Context, member, ZOO
from common import score
ctx = Context()                                       # carga la data y arma la grilla de grupos
tri, pri = ctx.rows("V1")                             # filas de ajuste y de predicción del fold
P = member(ctx, tri, pri, **ZOO["HLf_lag0"])          # un miembro: una ridge por hora evaluada, solo lag 0
print(score(P, ctx.d["Ytr"][pri], ctx.t[pri]))
```

El miembro solo debe quedar en el rango que da T28 para los miembros solos (0.37–0.42 en V1). Tarda unos segundos;
`HLc5` (5 × 5) tarda más. Cambia `sig`, `lam` y `tau` y mira qué pasa.

### Ejercicio 4 · Ensamblar dos modelos

**Enunciado.** Entrena dos miembros distintos del zoo (por ejemplo `HLf_lag0` y `GLtau30`), promedia sus predicciones
y compara los tres scores. Calcula la correlación de sus errores por variable.

**Solución guía.**

```python
import numpy as np
from common import scored
A = member(ctx, tri, pri, **ZOO["HLf_lag0"])
Bm = member(ctx, tri, pri, **ZOO["GLtau30"])
Yv, tv = ctx.d["Ytr"][pri], ctx.t[pri]
for n, P in [("A", A), ("B", Bm), ("promedio", (A + Bm) / 2)]:
    print(n, score(P, Yv, tv)[0])
m = scored(tv)
for v, nombre in enumerate(["RH", "T", "U", "V"]):
    ea, eb = (A[m][..., v] - Yv[m][..., v]).ravel(), (Bm[m][..., v] - Yv[m][..., v]).ravel()
    print(nombre, np.corrcoef(ea, eb)[0, 1])
```

El promedio debe superar a los dos. Usa la fórmula de la sección 1.9 con tu ρ para predecir cuánto debería bajar el
error, y compáralo con lo que mediste. Si un miembro es mucho peor que el otro, prueba pesos 0.3 / 0.7: en eso
consiste ajustar pesos de mezcla (y por qué conviene fijarlos antes de mirar, sección 2.3).

### Ejercicio 5 · Bootstrap por días

**Enunciado.** Con el ajustador del proyecto, mide si "GFS + sesgo" le gana a "GFS interpolado" en V1 de forma
robusta.

**Solución guía.** Siguiendo con el ejercicio 2:

```python
sys.path.insert(0, "train/exp/t25")
from fitter import paired_day_bootstrap
from common import scored
m = va & scored(t)
day = np.array([s[:8] for s in t]); days = sorted(set(day[m]))
def sse(P):   # error cuadrático por día y variable
    return np.array([[((P[m & (day == dd)][..., k] - Y[m & (day == dd)][..., k]) ** 2).sum()
                      for k in range(4)] for dd in days])
nd = np.array([(m & (day == dd)).sum() * 70 * 35 for dd in days])
print(paired_day_bootstrap(sse(B), sse(G), nd, k=10, draws=2000))
```

La media de la diferencia debe rondar +0.43 (0.304 − (−0.128), L3) con P(diff > 0) = 1: una ganancia enorme. Ahora
repítelo con dos modelos parecidos (los miembros del ejercicio 4) y mira el p05: así se ve una ganancia que podría
ser ruido. Compara el ancho del intervalo con el ruido de semillas de ±0.004 (L8).

### Para seguir

- Lee `train/exp/t25/h00.py` (95 líneas) y explica por qué ajusta solo con las 00 UTC.
- Lee la tabla "What I measured and ruled out" de `train/exp/t39/REPORT.md` y elige una idea; escribe antes cuál sería
  tu barra para aceptarla.

---

## 9. Lecturas recomendadas

Todas citadas en el Log o en los reportes del proyecto.

**Sobre esta competencia**

- Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E. y Castromonte, M. (2025). *Generating high-resolution
  climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* AI in
  Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143 (la tesis de referencia; L20, L21).

**Downscaling con redes y residuo sobre la interpolación**

- Höhlein et al. 2020, DeepRU: https://arxiv.org/pdf/2008.12257 (plan R1, R2).
- Serifi et al. 2021: https://www.frontiersin.org/journals/climate/articles/10.3389/fclim.2021.656479/full (R1).
- Doury, RCM-Emulator: https://github.com/antoinedoury/RCM-Emulator (`docs/INVESTIGACION.md`).
- Baño-Medina et al. 2020, validación y cambio de estación: https://gmd.copernicus.org/articles/13/2109/2020/gmd-13-2109-2020.pdf (R6).

**Posprocesamiento, árboles y ensambles**

- Schulz y Lerch 2021: https://arxiv.org/pdf/2106.09512v1.pdf (R3, R7).
- Rasp y Lerch 2018: https://arxiv.org/pdf/1805.09091 (R15).
- Shifts benchmark (ensambles bajo cambio de distribución): https://arxiv.org/pdf/2107.07455 (R15, R16).
- Análogos, AnalogsEnsemble: https://github.com/Weiming-Hu/AnalogsEnsemble (R17).

**Viento en terreno complejo y los Andes**

- Le Toumelin et al. 2024: https://npg.copernicus.org/articles/31/75/2024/npg-31-75-2024.pdf (R4).
- Dupuy et al. 2023: https://npg.copernicus.org/articles/30/553/2023/ (R21).
- Rosales et al. 2022, vientos de valle en la Cordillera Blanca: https://www.mdpi.com/2073-4433/13/2/344 (R20).

**El límite de los emuladores a escala fina**

- Rampal et al. 2025: https://arxiv.org/html/2507.06527v1 (T39).
- Annau et al. 2023: https://arxiv.org/abs/2302.08720 (T39).

**Dentro del repositorio**

- `odd/tasks/model-iteration.md`: el Log completo, de L1 a L76.
- `train/exp/t28/REPORT.md` y `train/exp/t39/REPORT.md`: los dos reportes de Fable.
- `models/README.md`: cómo se arma C15a.
- `app/engine/README.md`: el motor del producto.
