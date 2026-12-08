"""Generate train/submission_notebook.ipynb (markdown in Spanish for the jury, code in English).

  .venv/bin/python train/nb/make_notebook.py
"""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
DST = os.path.join(os.path.dirname(HERE), "submission_notebook.ipynb")
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Notebook de reproducibilidad · submissions C29u (LB público 0.51510) y C29um2 (LB público 0.51575)

Este notebook reproduce nuestras dos submissions finales: **C29u** (por defecto, la versión limpia) y **C29um2**
(C29u más un desplazamiento de la media del periodo de test con dos constantes ajustadas con sondas del leaderboard
público, sin su parte de RH a las 00 UTC, punto 15). C29u es **C28l** (LB 0.51504) con la mitad ens20 del slot U-Net
reemplazada por `0.5 · ens20 + 0.5 · UL`, donde UL son U-Nets entrenadas con una pérdida L1 y luego MSE (punto 14):
así, la mitad de ese ensamble de U-Nets viene de redes entrenadas con L1 y luego MSE. C28l es **C26** (LB 0.51469)
con la mitad Da del slot U-Net reemplazada por redes Da entrenadas con una pérdida L1 y luego MSE (punto 12); C26 es **C20d** (LB 0.51425) con la
RH de las 00 UTC reconstruida (punto 10); C20d es **C19** (LB 0.51392) más un miembro ridge para el
régimen seco (punto 8); C19 es **C18a** (LB 0.51259, descrita en los puntos 1–6) más tres piezas fijadas de antemano
(punto 7). La predicción combina cinco familias de modelos y un modelo especial para las 00 UTC:

1. **Slot U-Net** = 0.5 · **ens20** + 0.5 · **Da**:
   - **ens20**: el promedio con pesos iguales de **20 U-Nets residuales** entrenadas con toda la data de
     entrenamiento (pesos fp16 en `models/`).
   - **Da**: el promedio de **3 U-Nets de doble malla** (`train/exp/t46/dualnet.py --single-head`, semillas 0, 1 y 2,
     entrenadas con toda la data). Es la misma U-Net residual, más una rama gruesa que ve la malla GFS completa
     de 17×13 (con divergencia, vorticidad y punto de rocío) y se inyecta en el cuello de botella.
2. **zoo5**: el promedio con pesos iguales de **5 regresiones ridge "por hora"** que corrigen el GFS interpolado.
   Los píxeles que comparten la celda GFS más cercana comparten un modelo, y se ajusta un modelo distinto para cada
   hora evaluada (00, 03, …, 21 UTC), dando más peso a las horas de entrenamiento cercanas. Las 5 variantes cambian
   la vecindad (3×3 o 5×5 celdas), los lags y el peso de los días recientes.
3. **LGBr**: un modelo **LightGBM** por variable que corrige lo que le falta a **FBn3** (una ridge multivariable por
   píxel). Usa 140 entradas: el GFS interpolado, las 3×3 celdas GFS vecinas, la hora, el terreno, el viento y la
   corrección de FBn3.
4. **Mezcla con pesos por variable** en todas las horas evaluadas:

   | Variable | slot U-Net | zoo5 | LGBr |
   |---|---|---|---|
   | RH | 0.55 | 0.45 | 0 |
   | T | 0.40 | 0.45 | 0.15 |
   | U | 0.55 | 0.30 | 0.15 |
   | V | 0.55 | 0.35 | 0.10 |

5. **Modelo de las 00 UTC**: el WRF arranca de cero cada día a las 00 UTC, así que a esa hora el campo es casi una
   función del GFS del mismo instante. Una ridge por píxel ajustada solo con los frames de las 00 UTC reemplaza casi
   toda la mezcla a esa hora: `final = α · modelo00 + (1 − α) · mezcla`, con α = 0.56 (RH), 0.97 (T), 0.97 (U),
   0.96 (V).
6. La humedad relativa se recorta a [0, 100].
7. **C19** (`train/exp/t62/t62_build.py`) agrega a C18a:
   - **AR**, un **rollout autorregresivo lineal** en el espacio de las 75 primeras componentes principales del WRF
     (por variable): parte cada día del modelo de las 00 UTC y avanza hora a hora con una ridge sobre el estado
     anterior y el GFS (`train/exp/t58/t58_lib.py`). Tiene su propio peso, que se quita en proporción a los otros
     slots: RH 0.15, T 0.15, U 0, V 0.10.
   - **zoo5 no circular** (variante a1 de `train/exp/t43/zoo43.py`): las 4 ridges por hora de zoo5 se reajustan para
     las 03…21 UTC con la distancia horaria |hora − h| (sin dar la vuelta por medianoche) y sin las filas de las
     00 UTC, que el WRF arranca de cero. GLtau30 y las 00 UTC quedan igual.
   - **Compuerta por distancia para U y V**: para cada día de test, `d` es la distancia de Mahalanobis del (U, V)
     medio del GFS interpolado sobre el dominio respecto a los días de entrenamiento. Los días lejanos
     (`d > 1.5`, 19 de 33) mueven `min(w0, 0.12 · (d − 1.5))` del peso del slot U-Net a zoo5.

   Pesos por variable de C19 en las horas 03–21 UTC (antes de la compuerta):

   | Variable | slot U-Net | zoo5 a1 | LGBr | AR |
   |---|---|---|---|---|
   | RH | 0.4675 | 0.3825 | 0 | 0.15 |
   | T | 0.34 | 0.3825 | 0.1275 | 0.15 |
   | U | 0.55 | 0.30 | 0.15 | 0 |
   | V | 0.495 | 0.315 | 0.09 | 0.10 |

8. **C20d** (`train/exp/t66/t66_build.py --config add_tau10`) agrega a C19 un sexto miembro al slot de zoo5 a1:
   **DRY_tau10**, las mismas 5 ridges de zoo5 a1 reajustadas con un peso extra por día que favorece el régimen seco
   que empieza el 26 de mayo de 2024 (peso 1 desde esa fecha y `exp(−(26 de mayo − t) / 10 días)` antes). En las
   03–21 UTC el slot de zoo pasa a ser `(5 · zoo5 a1 + DRY_tau10) / 6`; la compuerta de U y V mueve el peso hacia
   este slot. Todo lo demás (pesos, AR, LGBr, slot U-Net, modelo de las 00 UTC) es igual que en C19.
9. **C20dm** (`train/exp/t66/t66_build.py --config add_tau10`, el desplazamiento de `train/exp/t63/t63_build.py`)
   es C20d más `λ_v · D_v`, con `D_v` = la media sobre los 33 días de test de (zoo5 a1 − slot U-Net) para cada hora
   evaluada y píxel, calculada con los miembros de C19, y **λ_RH = −0.2534, λ_V = +0.1102** (T y U sin cambio);
   luego se redondea a 3 decimales y la RH se recorta a [0, 100]. **Estas dos constantes se ajustaron con sondas del
   leaderboard público** (T63, L110 de `odd/tasks/model-iteration.md`: 8 submissions C19 ± 0.3 · D_v y el vértice de
   la parábola de cada variable), así que C20dm usa información del leaderboard público; **C20d es la versión
   limpia**, sin ninguna constante ajustada al leaderboard.
10. **C26** (`train/exp/t83/t83_build.py`, T83) cambia C20d solo en la RH de las 00 UTC, salvo el rollout:
    - el modelo de las 00 UTC de la RH agrega entradas de presión de vapor (`rh_phys=True` de
      `train/exp/t25/h00.py`: `e = RH · es(T) / 100`, `es(T)`, `RH² / 100` y las 3×3 celdas GFS de T) y se ajusta
      con todos los frames de las 00 UTC del entrenamiento; para T, U y V es el mismo modelo de antes;
    - a las 00 UTC, solo para la RH, el peso de zoo en la mezcla pasa al slot U-Net (zoo con peso 0);
    - **α_RH = 0.7049** (antes 0.5615), ajustado por mínimos cuadrados con las filas de RH de las 00 UTC de las
      validaciones de junio (V1) y del 16 al 30 de junio (V2), con etiquetas de entrenamiento solamente (ni test ni
      leaderboard);
    - el rollout AR se vuelve a correr partiendo del nuevo frame de las 00 UTC (con `rh_phys` también en la elección
      interna de su λ); sus pesos no cambian (RH 0.15, T 0.15, U 0, V 0.10), pero como el rollout acopla las
      variables, T y V también cambian un poco en las 03–21 UTC.

    Todo lo demás es igual que en C20d.
11. **C26m2** (`train/exp/t83/t83_build.py`) es C26 más `λ · D`, con el mismo `D_v` del punto 9 pero **sin la parte
    de RH a las 00 UTC**: λ_RH = −0.2534 solo en las 03–21 UTC (0 a las 00 UTC) y λ_V = +0.1102 en todas las horas
    evaluadas (T y U sin cambio); luego se redondea a 3 decimales y la RH se recorta a [0, 100]. **Estas dos
    constantes se ajustaron con sondas del leaderboard público** (T63, L110 de `odd/tasks/model-iteration.md`: las
    mismas de C20dm), así que C26m2 usa información del leaderboard público. La parte de RH a las 00 UTC se quita
    porque la reconstrucción del punto 10 ya saca el zoo de la RH a esa hora (T83, L139), y así no se cuenta dos
    veces. **C26 es la versión limpia**, sin ninguna constante ajustada al leaderboard.
12. **C28l** (`train/exp/t90/t90_build.py`, T90) cambia C26 solo en la mitad Da del slot U-Net:
    `slot = 0.5 · ens20 + 0.5 · DaL`, donde **DaL** es el promedio de 3 redes Da (semillas 0, 1 y 2, entrenadas con
    toda la data) con la misma arquitectura, las mismas entradas y los mismos hiperparámetros que Da, pero
    **entrenadas con una pérdida en dos etapas: L1 (error absoluto medio) en las épocas 1–30 y luego MSE (error
    cuadrático medio, la pérdida de Da) en las épocas 31–40** (`train/exp/t90/dualnet90.py --single-head --split full
    --l1-epochs 30`). Esa opción solo cambia la pérdida del entrenamiento: la red, la preparación de entradas y la
    predicción son las de `dualnet.py` (el notebook lo comprueba sobre el código), así que DaL se predice igual que
    Da. Se usa para las 4 variables; todo lo demás (la RH de las 00 UTC del punto 10, α_RH, el rollout, los
    coeficientes y la compuerta de U y V, que ahora actúa sobre el nuevo slot) es igual que en C26.
13. **C28lm2** (`train/exp/t90/t90_build.py`) es C28l más exactamente el desplazamiento del punto 11: el mismo `D_v`
    (calculado con los miembros de C19, es decir, con el Da original y no con DaL), λ_RH = −0.2534 solo en las
    03–21 UTC (0 a las 00 UTC) y λ_V = +0.1102 en todas las horas evaluadas (T y U sin cambio); luego se redondea a
    3 decimales y la RH se recorta a [0, 100]. **Estas dos constantes se ajustaron con sondas del leaderboard
    público, sin la parte de RH a las 00 UTC** (T63, L110 y L141 de `odd/tasks/model-iteration.md`: las mismas de
    C26m2), así que C28lm2 usa información del leaderboard público. **C28l es la versión limpia**, sin ninguna
    constante ajustada al leaderboard.
14. **C29u** (`train/exp/t92/t92_build.py`, T92) cambia C28l solo en la mitad ens20 del slot U-Net:
    `slot = 0.5 · ens20u + 0.5 · DaL`, con `ens20u = 0.5 · ens20 + 0.5 · UL`, donde **UL** es el promedio de 6 U-Nets
    (semillas 0 a 5, entrenadas con toda la data) con la misma arquitectura, las mismas entradas y los mismos
    hiperparámetros que el miembro F64 de ens20 (ancho 64, lags −2…+2, base con sesgo, 35 épocas, lr 2e-3), pero
    **entrenadas con una pérdida en dos etapas: L1 (error absoluto medio) en las épocas 1–26 y luego MSE (error
    cuadrático medio, la pérdida de ens20) en las épocas 27–35** (`train/exp/t92/unet92.py --split full
    --l1-epochs 26`). Es decir, **la mitad del ensamble de U-Nets de ese slot (la mitad ens20) viene de redes
    entrenadas con una pérdida L1 y luego MSE**. Esa opción solo cambia la pérdida del entrenamiento: `unet92.py` es
    `unet.py` más unos pocos bloques que no tocan la red, la preparación de entradas ni la predicción (el notebook lo
    comprueba sobre el código), así que UL se predice igual que los miembros de ens20. Se usa para las 4 variables;
    todo lo demás (DaL, la RH de las 00 UTC del punto 10, α_RH, el rollout, los coeficientes y la compuerta de U y V,
    que ahora actúa sobre el nuevo slot) es igual que en C28l.
15. **C29um2** (`train/exp/t92/t92_build.py`) es C29u más exactamente el desplazamiento de los puntos 11 y 13: el
    mismo `D_v` (calculado con los miembros de C19, es decir, con ens20 y el Da original, sin UL ni DaL),
    λ_RH = −0.2534 solo en las 03–21 UTC (0 a las 00 UTC) y λ_V = +0.1102 en todas las horas evaluadas (T y U sin
    cambio); luego se redondea a 3 decimales y la RH se recorta a [0, 100]. **Estas dos constantes se ajustaron con
    sondas del leaderboard público, sin la parte de RH a las 00 UTC** (T63, L110 y L141 de
    `odd/tasks/model-iteration.md`: las mismas de C26m2 y C28lm2), así que C29um2 usa información del leaderboard
    público. **C29u es la versión limpia**, sin ninguna constante ajustada al leaderboard.

Las ridges no tienen azar: se reajustan aquí mismo con la data oficial (FBn3 ~2 min y las 5 ridges por hora ~3 min
con 4 núcleos de CPU; el notebook entero usa < 3 GB de RAM), en vez de guardar cientos de MB de coeficientes. El
modelo de las 00 UTC (3 MB) sí se guarda en `models/h00_full.npz`, y el notebook comprueba que el reajuste da lo
mismo. Los 4 modelos LightGBM de LGBr (~80 MB, `models/LGBr_full_{RH,T,U,V}.txt`) sí se guardan, porque entrenarlos
toma ~90 min de CPU; el notebook comprueba su sha256 y predice con ellos. Los pesos de las 3 redes Da (fp32, 35 MB
cada una) vienen de la salida del notebook privado de Kaggle que las entrenó (`rodrigopiantoanton/bh-t52-da`); el
notebook comprueba su sha256 (guardado en `models/manifest.json`) y predice el test con ellas en CPU (~1 min).
Los pesos de las 3 redes DaL de C28l y C28lm2 (fp32, 35 MB cada una) vienen igual de la salida del notebook privado
de Kaggle que las entrenó (`rodrigopiantoanton/bh-t90-full`), con su sha256 en el manifest y la misma predicción en
CPU (~1 min).
Los pesos de las 6 redes UL de C29u y C29um2 (fp32, 33 MB cada una) se entrenaron en una T4 de Colab privada y
vienen del dataset privado de Kaggle `rodrigopiantoanton/bh-t92-cfull` (copia byte a byte de esa corrida), con su
sha256 en el manifest; se predicen en CPU con el mismo camino que los miembros de ens20 (~1 min cada una).
Las tres piezas de C19, el miembro seco de C20d y el modelo de las 00 UTC con `rh_phys` y el rollout de C26 también
se reajustan aquí con la data oficial (~3 min, ~2.5 min y ~2 min): no guardan pesos.

Tiene dos modos, que se eligen con la variable `MODE` de la celda siguiente. La variable `TARGET` elige la
submission: `"C29u"` (por defecto), `"C29um2"` (LB 0.51575: C29u más el punto 15, con las dos constantes ajustadas
en el leaderboard público), `"C28l"` (LB 0.51504: C29u sin el punto 14, con la mitad ens20 del slot = ens20),
`"C28lm2"` (LB 0.51571: C28l más el punto 13, con las dos constantes ajustadas
en el leaderboard público), `"C26"` (LB 0.51469: C28l con el Da original, sin el punto 12), `"C26m2"` (LB 0.51532:
C26 más el punto 11, con las dos constantes ajustadas en el leaderboard público), `"C20d"` (LB 0.51425: C26 sin el punto 10), `"C20dm"` (LB 0.51481: C20d más el punto 9, con
las dos constantes ajustadas en el leaderboard público), `"C19"` (LB 0.51392: C20d sin el punto 8), `"C18a"` (LB 0.51259: C19 sin el punto 7), `"C17b"` (LB 0.51159: la misma receta con el slot U-Net = ens20, sin Da),
`"C15a"` (LB 0.51077: 0.60 · ens20 + 0.40 · zoo8, la misma idea sin LightGBM ni Da y con pesos iguales para las 4
variables), o las anteriores `"C10"` (LB 0.49673) y `"C1"` (LB 0.49650), que solo usan las U-Nets con una corrección
lineal del viento a las 00 UTC (y, en C10, una proyección PCA).

| Modo | Qué hace | Tiempo aproximado |
|---|---|---|
| `"predict"` (por defecto) | Carga los pesos fp16 de `models/` (en Kaggle: el dataset privado `rodrigopiantoanton/bh-weights` y, para C17b, C18a, C19, C20d, C20dm, C26, C26m2, C28l y C28lm2, la salida del notebook privado `rodrigopiantoanton/bh-t22b-full` con los modelos LightGBM; para C18a, C19, C20d, C20dm, C26, C26m2, C28l y C28lm2 también la salida del notebook privado `rodrigopiantoanton/bh-t52-da` con las 3 redes Da; para C28l, C28lm2, C29u y C29um2 además la salida del notebook privado `rodrigopiantoanton/bh-t90-full` con las 3 redes DaL; para C29u y C29um2 además el dataset privado `rodrigopiantoanton/bh-t92-cfull` con las 6 redes UL; todos adjuntos como inputs), predice el periodo de test con las U-Nets, reajusta las ridges, predice LGBr y escribe `submission.csv`. ~30 min en una CPU de 4 núcleos; las U-Nets tardan pocos minutos en GPU |
| `"train"` | Reentrena los 20 miembros desde la data oficial, con sus semillas fijas, y luego hace lo mismo que `predict`; para C17b y C18a también reentrena LightGBM (`train/exp/t23/ridge_oof.py` y `train/exp/t22b/t22b_lgb.py`, semilla 0, ~90 min con 4 CPU); para C18a, C19, C20d, C20dm, C26, C26m2, C28l y C28lm2 también las 3 redes Da (`train/exp/t46/dualnet.py --single-head --split full --seed 0/1/2`, ~16 min cada una en una T4); para C28l, C28lm2, C29u y C29um2 además las 3 redes DaL (`train/nb/c28l/dualnet90.py --single-head --split full --l1-epochs 30 --seed 0/1/2`, ~16 min cada una en una T4); para C29u y C29um2 además las 6 redes UL (`train/nb/c29u/unet92.py --split full --l1-epochs 26 --seed 0…5` con los demás argumentos del miembro F64, ~14 min cada una en una T4). ~70 min en Kaggle con 2× T4, más Da, ridges y LightGBM |

Reglas que cumple: solo usa la data oficial de la competencia (`train.npz`, `test.npz`, `static.npz`), semillas fijas,
rutas relativas y pesos en `models/`. El código de entrenamiento y de predicción es el mismo que usamos en los
experimentos (`train/exp/unet.py`, `train/exp/t46/dualnet.py`, `train/exp/fam2/fam_b.py`, `train/exp/t29/zoo.py`,
`train/exp/t41/zoo5_full.py`, `train/exp/t22b/t22b_lgb.py`, `train/exp/t25/h00.py`, `train/common.py`); este
notebook solo lo orquesta. Las copias son el camino de predicción de `dualnet.py` (`train/nb/da_repro.py`),
porque ese script entrena y predice dentro de una sola función (la red se importa del mismo `dualnet.py`), y para
C19 copias byte a byte de `train/exp/t58/t58_lib.py`, `train/exp/t58/t54_lib.py` y `train/exp/t43/zoo43.py` en
`train/nb/c19/` (sha256 verificado contra el manifest) más los bloques de `train/exp/t62/t62_build.py` que arman C19,
convertidos en funciones (`train/nb/c19_repro.py`), y para C20d una copia byte a byte de `train/exp/t66/t66_lib.py`
en `train/nb/c20d/` más el bloque de `train/exp/t66/t66_build.py` que reajusta el miembro seco
(`train/nb/c20d_repro.py`), para C20dm el cálculo de `D_v` y el desplazamiento de `t66_build.py` convertidos en
funciones (`train/nb/c20dm_repro.py`), para C26 y C26m2 una copia byte a byte de `train/exp/t83/t83_lib.py` en
`train/nb/c26/` más los bloques de `train/exp/t83/t83_build.py` que arman C26 y C26m2, convertidos en funciones
(`train/nb/c26_repro.py`), y para C28l y C28lm2 una copia byte a byte de `train/exp/t90/dualnet90.py` en
`train/nb/c28l/` (el script del modo `train` de DaL y la referencia de la comprobación de que su camino de
predicción es el de `dualnet.py`) más `train/nb/c28l_repro.py`, y para C29u y C29um2 una copia byte a byte de
`train/exp/t92/unet92.py` en `train/nb/c29u/` (el script del modo `train` de UL y la referencia de la comprobación
de que es `unet.py` más solo los bloques de T92) más `train/nb/c29u_repro.py`; UL se predice con el mismo camino de
`unet.py` que ens20.
""")

code("""
# Configuration
MODE = "predict"   # "predict": fp16 weights from models/  |  "train": retrain the 20 members, then predict
TARGET = "C29u"    # "C29u": C28l with the ens20 half of the U-Net slot = 0.5 ens20 + 0.5 mean of 6 U-Nets trained
                   # with an L1-then-MSE loss (T92: unet92.py --l1-epochs 26)  |  "C29um2": C29u + the C26m2 shift
                   # (RH -0.2534 at 03-21 UTC, V +0.1102; fitted on public-leaderboard probes, T63)
                   # |  "C28l": C26 with the Da half of the U-Net slot from 3 Da nets trained with an L1-then-MSE loss
                   # (T90: dualnet90.py --l1-epochs 30)  |  "C28lm2": C28l + the C26m2 shift (RH -0.2534 at 03-21
                   # UTC, V +0.1102; fitted on public-leaderboard probes, T63)
                   # |  "C26": C20d + the 00 UTC RH rebuild (T83: h00 rh_phys, zoo 0 at 00 UTC RH, alpha_RH 0.7049,
                   # rollout re-run)  |  "C26m2": C26 + the C19m period-mean shift without its 00 UTC RH part (RH
                   # -0.2534 at 03-21 UTC, V +0.1102; fitted on public-leaderboard probes, T63)
                   # |  "C20d": C19 + dry-regime zoo member add_tau10 (T66)  |  "C20dm": C20d + the C19m period-mean
                   # shift (lambda RH -0.2534, V +0.1102, fitted on public-leaderboard probes, T63)  |  "C19": C18a + rollout member,
                   # non-circular zoo5 (a1), U/V distance gate  |  "C18a": C17b
                   # with the U-Net slot 0.5 ens20 + 0.5 Da (3 dual-grid nets)  |  "C17b": per-variable weights on
                   # ens20, zoo5, LGBr + 00 UTC model  |  "C15a": 0.60 ens20 + 0.40 zoo8 + 00 UTC model
                   # |  "C10": C1 + PCA projection (k=75)  |  "C1"
SMOKE = False      # True: quick code-path check (1 member; in train mode only 1 epoch; the ridges still refit)

import os, time
T_START = time.time()
MODE = os.environ.get("BH_MODE", MODE)                     # optional overrides for automated runs
TARGET = os.environ.get("BH_TARGET", TARGET)
SMOKE = os.environ.get("BH_SMOKE", str(SMOKE)).lower() in ("1", "true", "yes")
assert MODE in ("predict", "train"), MODE
assert TARGET in ("C29u", "C29um2", "C28l", "C28lm2", "C26", "C26m2", "C20d", "C20dm", "C19", "C18a", "C17b", "C15a",
                  "C10", "C1"), TARGET
RIDGES = TARGET in ("C15a", "C17b", "C18a", "C19", "C20d", "C20dm", "C26", "C26m2", "C28l", "C28lm2", "C29u", "C29um2")  # FBn3, the zoo, 00 UTC model
DA_SLOT = TARGET in ("C18a", "C19", "C20d", "C20dm", "C26", "C26m2", "C28l", "C28lm2", "C29u", "C29um2")   # the U-Net slot 0.5 ens20 + 0.5 Da
LGBR_ZOO5 = TARGET in ("C17b", "C18a", "C19", "C20d", "C20dm", "C26", "C26m2", "C28l", "C28lm2", "C29u", "C29um2")  # zoo5, LGBr, C17b coefficients
C19_PIECES = TARGET in ("C19", "C20d", "C20dm", "C26", "C26m2", "C28l", "C28lm2", "C29u", "C29um2")  # the rollout AR, zoo5 a1 and the gate
DRY_ZOO = TARGET in ("C20d", "C20dm", "C26", "C26m2", "C28l", "C28lm2", "C29u", "C29um2")  # targets with the dry-regime zoo member (C20d)
RH00 = TARGET in ("C26", "C26m2", "C28l", "C28lm2", "C29u", "C29um2")         # targets with the 00 UTC RH rebuild (C26)
DA_L1 = TARGET in ("C28l", "C28lm2", "C29u", "C29um2")        # targets with the L1 -> MSE Da half of the slot (C28l)
ENS_UL = TARGET in ("C29u", "C29um2")                         # targets with the ens20 half 0.5 ens20 + 0.5 UL (C29u)
SHIFT = TARGET in ("C20dm", "C26m2", "C28lm2", "C29um2")      # targets with the public period-mean shift lambda . D
BASE = {"C20dm": "C20d", "C26m2": "C26", "C28lm2": "C28l", "C29um2": "C29u"}.get(TARGET, TARGET)  # the clean submission a shift is added to
print("MODE =", MODE, "| TARGET =", TARGET, "| SMOKE =", SMOKE)
""")

md("""
## 1. Entorno y rutas

El notebook detecta si corre en Kaggle o en local. En local, la raíz del repositorio es la carpeta actual
(o su carpeta padre si se abre desde `train/`). En Kaggle, el código está en `/kaggle/working/bh` o en un dataset
de `/kaggle/input`, y la data oficial se lee del directorio de la competencia en `/kaggle/input`.
Todas las rutas del repositorio son relativas a su raíz: `data/`, `models/`, `train/`.

Los pesos se buscan, en orden, en `$BH_MODELS`, en `models/` y en cualquier dataset adjunto en `/kaggle/input` que
contenga `manifest.json` y los 20 archivos `.pt`. En Kaggle basta con adjuntar el dataset privado
`rodrigopiantoanton/bh-weights` (*Add Input → Your Datasets*). Los modelos LightGBM de C17b se buscan en la misma
carpeta, en `models/` y en cualquier input de `/kaggle/input` que los contenga: en Kaggle, la salida del notebook
privado `rodrigopiantoanton/bh-t22b-full`, que los entrenó (*Add Input → Your Work*). Las 3 redes Da de C18a se
buscan igual (en `$BH_DA`, en `models/` o en cualquier input): en Kaggle, la salida del notebook privado
`rodrigopiantoanton/bh-t52-da`, que las entrenó (*Add Input → Your Work*). C19, C20d, C20dm, C26 y C26m2 usan esos
mismos inputs. C28l y C28lm2 también, más las 3 redes DaL, que se buscan en `$BH_DA_L1`, en `models/` o en cualquier
input: en Kaggle, la salida del notebook privado `rodrigopiantoanton/bh-t90-full`, que las entrenó (*Add Input →
Your Work*). C29u y C29um2 usan los mismos inputs que C28l, más las 6 redes UL, que se buscan en `$BH_UL`, en
`models/` o en cualquier input: en Kaggle, el dataset privado `rodrigopiantoanton/bh-t92-cfull` (*Add Input → Your
Datasets*).
""")

code("""
import sys, glob, json, gc
import numpy as np


def find_root():
    here = os.path.abspath(os.getcwd())
    cands = [here, os.path.dirname(here), "/kaggle/working/bh"]
    cands += [p[: -len("/train/nb/bh_repro.py")] for p in glob.glob("/kaggle/input/**/train/nb/bh_repro.py", recursive=True)]
    for c in cands:
        if os.path.isfile(os.path.join(c, "train", "nb", "bh_repro.py")):
            return c
    raise FileNotFoundError("run this notebook from the repository root or from train/")


ROOT = find_root()
sys.path.insert(0, os.path.join(ROOT, "train", "nb"))
import bh_repro as R
R.setup_paths(ROOT)                  # train/, train/exp/, train/exp/t25, train/exp/t29, train/nb/ on sys.path
os.chdir(ROOT)                       # from here on, repository paths are relative

import torch
from common import load, write_submission, hours, VARS

KAGGLE = R.on_kaggle()
MODELS = R.find_models(ROOT, weights=(MODE == "predict"))   # train mode only needs manifest.json
OUT = os.environ.get("BH_OUT") or ("/kaggle/working" if KAGGLE else os.path.join("train", "nb", "out"))
os.makedirs(OUT, exist_ok=True)
print("environment:", "Kaggle" if KAGGLE else "local", "| root:", ROOT, "| models:", MODELS, "| outputs:", OUT)
print("torch", torch.__version__, "| GPUs:", torch.cuda.device_count(), "| CPUs:", os.cpu_count())
""")

md("""
## 2. Data oficial

`train/common.py` busca `train.npz`, `test.npz`, `static.npz` y `sample_submission.csv` en `data/` (local) o en
`/kaggle/input` (Kaggle). El entrenamiento cubre del 18 de febrero al 30 de junio de 2024 y el test del 2 de julio
al 4 de agosto de 2024, con GFS horario a 27 km (17×13) y WRF a 3 km (70×35) para RH, T, U y V.
""")

code("""
d = load()
print("train X", d["Xtr"].shape, "Y", d["Ytr"].shape, d["ttr"][0], "->", d["ttr"][-1])
print("test  X", d["Xte"].shape, d["tte"][0], "->", d["tte"][-1])
""")

md("""
## 3. Miembros del ensamble de U-Nets

`models/manifest.json` lista los 20 miembros con los argumentos exactos con los que se entrenaron, su semilla y el
sha256 de cada archivo de pesos. Todos usan `split=full` (toda la data de entrenamiento), la base
GFS interpolado + sesgo medio por hora y celda, y lags de GFS de −2 a +2 horas. Se diferencian en ancho, tasa de
aprendizaje, semilla y algunas variantes de entrada (`thermo`, `hdiff`, `doury`, `nolearned`, `scoredw`, `metricloss`),
que aportan diversidad al ensamble. La entrada `c17b` del manifest guarda la receta de C17b: los coeficientes por
variable y por hora sobre [ens20, zoo5, LGBr, modelo00], los 5 miembros de zoo5, el sha256 y los argumentos de
entrenamiento de los modelos LightGBM. La entrada `c18a` guarda lo que C18a agrega a C17b: el slot U-Net
(0.5 · ens20 + 0.5 · Da), los argumentos de entrenamiento de Da, sus semillas y el sha256 de sus pesos. La entrada
`c19` guarda lo que C19 agrega a C18a: los pesos del rollout, la configuración del rollout, de zoo5 a1 y de la
compuerta (κ, d0 y las distancias `d` de los días de test con que se construyó C19), los coeficientes finales y el
sha256 de las copias del código. La entrada `c20d` guarda lo que C20d agrega a C19: la configuración del miembro seco
(`add_tau10`: inicio del régimen seco, τ = 10 días, los 5 miembros) y el sha256 de la copia de `t66_lib.py`; sus
coeficientes son los de `c19`. La entrada `c20dm` guarda lo que C20dm agrega a C20d: las constantes λ (marcadas como
ajustadas con sondas del leaderboard público, T63), la definición de `D_v` y sus estadísticas en la corrida original
(`<D, D>/N` y la media por variable), que el notebook usa como control. La entrada `c26` guarda lo que C26 agrega a
C20d: el modelo de las 00 UTC con `rh_phys`, α_RH, la fila de coeficientes de la RH a las 00 UTC, el λ del rollout
reajustado y el sha256 de la copia de `t83_lib.py`. La entrada `c26m2` guarda lo que C26m2 agrega a C26: las
constantes λ (RH solo en las 03–21 UTC; marcadas como ajustadas con sondas del leaderboard público, T63) y las
estadísticas de `D_v` de las corridas originales (T63 y T83), que el notebook usa como control. La entrada `c28l`
guarda lo que C28l cambia en C26: el slot U-Net (0.5 · ens20 + 0.5 · DaL), los argumentos de entrenamiento de DaL
(los de Da más `l1_epochs` = 30), sus semillas, el sha256 de sus pesos y de sus predicciones en GPU, la diferencia
media DaL − Da de la corrida original (control) y el sha256 de la copia de `dualnet90.py`. La entrada `c28lm2`
guarda lo que C28lm2 agrega a C28l: las mismas constantes λ y estadísticas de `D_v` de `c26m2` (marcadas como
ajustadas con sondas del leaderboard público). La entrada `c29u` guarda lo que C29u cambia en C28l: la mitad ens20
del slot (0.5 · ens20 + 0.5 · UL), los argumentos de entrenamiento de UL (los del miembro F64 más `l1_epochs` = 26),
sus 6 semillas, el sha256 de sus pesos y de sus predicciones en GPU, la diferencia media UL − ens20 de la corrida
original (control) y el sha256 de la copia de `unet92.py`. La entrada `c29um2` guarda lo que C29um2 agrega a C29u:
las mismas constantes λ y estadísticas de `D_v` de `c28lm2` (marcadas como ajustadas con sondas del leaderboard
público). La entrada `c15a` guarda la receta de C15a (pesos de la mezcla, α de las 00 UTC, argumentos de FBn3 y las 7 ridges por hora).
""")

code("""
import pandas as pd

manifest = R.load_manifest(MODELS)
members = manifest["members"]
if SMOKE:                                        # quickest member only
    members = [min(members, key=lambda m: m["minutes_t4"])]
FLAGS = ("thermo", "hdiff", "doury", "nolearned", "metricloss")
table = pd.DataFrame([{
    "name": m["name"], "seed": m["seed"], "width": m["args"]["width"], "lr": m["args"]["lr"],
    "epochs": m["args"]["epochs"], "lags": m["args"]["lags"], "drop": m["args"]["drop"],
    "options": " ".join([f for f in FLAGS if m["args"].get(f)] + ([f"scoredw={m['args']['scoredw']}"] if m["args"].get("scoredw", 1) != 1 else [])),
} for m in members])
if LGBR_ZOO5:
    C17 = R.load_recipe(ROOT, manifest, "c17b")       # the Kaggle dataset's manifest (version 2) predates C17b
    print(len(members), "members | C17b weights", C17["weights"], "| 00 UTC alphas",
          {k: round(v, 4) for k, v in C17["alpha00"].items()})
    print("zoo5 members:", C17["zoo5"]["members"], "| FBn3", C17["fbn3"]["args"])
    print("LGBr boosters:", C17["lgbr"]["files"], "| best_iter", C17["lgbr"]["best_iter"])
if DA_SLOT:
    C18 = R.load_recipe(ROOT, manifest, "c18a")       # C18a = C17b with the U-Net slot 0.5 ens20 + 0.5 Da
    print("C18a U-Net slot", C18["slot"], "| Da seeds", C18["da"]["seeds"], "| Da args", C18["da"]["args"])
    print("Da weights:", C18["da"]["files"], "| from", C18["da"]["source_kernel"])
if C19_PIECES:
    C19 = R.load_recipe(ROOT, manifest, "c19")        # C19 = C18a + rollout AR, zoo5 a1, U/V distance gate
    print("C19 rollout weights", C19["rollout"]["w_R"], "| zoo5 a1 refit", C19["zoo_a1"]["refit_a1"],
          "| gate", {k: C19["gate"][k] for k in ("vars", "kappa", "d0")})
if DRY_ZOO:
    C20D = R.load_recipe(ROOT, manifest, "c20d")      # C20d = C19 + dry-regime zoo member add_tau10
    assert C20D["coef"] == "c19", C20D["coef"]
    print("C20d dry zoo member", {k: C20D["dry_zoo"][k] for k in ("config", "onset", "tau_days", "members")})
if TARGET == "C20dm":
    C20DM = R.load_recipe(ROOT, manifest, "c20dm")    # C20dm = C20d + the C19m period-mean shift
    assert C20DM["base_recipe"] == "c20d" and C20DM["lam_fitted_on_public_leaderboard"], C20DM["base_recipe"]
    print("C20dm shift lambda (fitted on public-leaderboard probes, T63):", C20DM["lam"])
if RH00:
    C26 = R.load_recipe(ROOT, manifest, "c26")        # C26 = C20d + the 00 UTC RH rebuild (T83)
    assert C26["base_recipe"] == "c20d", C26["base_recipe"]
    print("C26 00 UTC RH:", {k: C26["h00_rh"][k] for k in ("rh_phys", "lam", "alpha_rh")}, "| coefficients",
          C26["coef_00UTC_RH"], "| rollout", {k: C26["rollout"][k] for k in ("rh_phys_inner", "lam")})
if TARGET == "C26m2":
    C26M2 = R.load_recipe(ROOT, manifest, "c26m2")    # C26m2 = C26 + the C19m shift without its 00 UTC RH part
    assert C26M2["base_recipe"] == "c26" and C26M2["lam_fitted_on_public_leaderboard"], C26M2["base_recipe"]
    print("C26m2 shift lambda (fitted on public-leaderboard probes, T63; RH at 03-21 UTC only):", C26M2["lam"])
if DA_L1:
    C28L = R.load_recipe(ROOT, manifest, "c28l")      # C28l = C26 with the Da half of the slot from L1 -> MSE Da
    assert C28L["base_recipe"] == "c26", C28L["base_recipe"]
    print("C28l U-Net slot", C28L["slot"], "| DaL seeds", C28L["da_l1"]["seeds"], "| DaL args", C28L["da_l1"]["args"])
    print("DaL weights:", C28L["da_l1"]["files"], "| from", C28L["da_l1"]["source_kernel"])
if TARGET == "C28lm2":
    C28LM2 = R.load_recipe(ROOT, manifest, "c28lm2")  # C28lm2 = C28l + the C26m2 shift
    assert C28LM2["base_recipe"] == "c28l" and C28LM2["lam_fitted_on_public_leaderboard"], C28LM2["base_recipe"]
    print("C28lm2 shift lambda (fitted on public-leaderboard probes, T63; RH at 03-21 UTC only):", C28LM2["lam"])
if ENS_UL:
    C29U = R.load_recipe(ROOT, manifest, "c29u")      # C29u = C28l with the ens20 half 0.5 ens20 + 0.5 UL
    assert C29U["base_recipe"] == "c28l", C29U["base_recipe"]
    print("C29u ens20 half", C29U["ens_half"], "| slot", C29U["slot"], "| UL seeds", C29U["ul"]["seeds"], "| UL args",
          C29U["ul"]["args"])
    print("UL weights:", C29U["ul"]["files"], "| from", C29U["ul"]["source_dataset"])
if TARGET == "C29um2":
    C29UM2 = R.load_recipe(ROOT, manifest, "c29um2")  # C29um2 = C29u + the C26m2 shift
    assert C29UM2["base_recipe"] == "c29u" and C29UM2["lam_fitted_on_public_leaderboard"], C29UM2["base_recipe"]
    print("C29um2 shift lambda (fitted on public-leaderboard probes, T63; RH at 03-21 UTC only):", C29UM2["lam"])
if TARGET == "C15a":
    C15 = manifest["c15a"]
    print(len(members), "members | C15a weights", C15["weights"], "| 00 UTC alphas",
          {k: round(v, 4) for k, v in C15["alpha00"].items()})
    print("zoo members:", list(C15["zoo"]["members"]), "+ FBn3", C15["fbn3"]["args"])
elif TARGET in ("C17b", "C10", "C1"):
    print(len(members), "members | 00 UTC wind fix alpha =", manifest["windfix_alpha"])
table
""")

md("""
## 4a. Modo `train`: reentrenar los miembros

Cada miembro se entrena con `train/exp/unet.py` y sus argumentos guardados (incluida la semilla), en una cola por
GPU en paralelo. Cada entrenamiento guarda los pesos EMA y la predicción del test. Luego los pesos se exportan
a fp16 en `OUT/models/`, sin tocar los pesos congelados de `models/`. También se reajustan los modelos pequeños
(corrección de viento de C1, base PCA de C10 y modelo de las 00 UTC de C15a) y se guardan en `OUT/models/`.
Las redes UL de C29u se entrenan en la sección 5a; las Da de C18a y las DaL de C28l, en la sección 5b.
""")

code("""
if MODE == "train":
    TRAIN_DIR = os.path.join(OUT, "train_out")
    NEW_MODELS = os.path.join(OUT, "models")
    os.makedirs(NEW_MODELS, exist_ok=True)
    t0 = time.time()
    codes = R.train_members(ROOT, members, TRAIN_DIR, epochs=1 if SMOKE else None)
    print(f"training done in {(time.time() - t0) / 60:.1f} min")
    assert all(c == 0 for c in codes.values()), codes
    P_sum = None
    new = []
    for m in members:
        sha = R.export_fp16(os.path.join(TRAIN_DIR, f"{m['name']}.pt"), os.path.join(NEW_MODELS, m["file"]))
        new.append(dict(m, sha256=sha, bytes=os.path.getsize(os.path.join(NEW_MODELS, m["file"]))))
        x = np.load(os.path.join(TRAIN_DIR, f"{m['name']}_test.npy")).astype(np.float32)
        P_sum = x if P_sum is None else P_sum + x
    windfix = R.fit_windfix(d)                     # closed-form ridge on the training 00 UTC hours
    np.save(os.path.join(NEW_MODELS, "windfix00.npy"), np.asarray(R.windfix_weights(windfix)))
    pca_mu, pca_V = R.fit_pca(d, manifest["pca"]["k"])     # PCA of the training WRF fields (no model involved)
    np.savez(os.path.join(NEW_MODELS, manifest["pca"]["file"]), mu=pca_mu, V=pca_V)
    h00_model = R.fit_h00(d)                       # 00 UTC cold-start ridge on all training 00 UTC frames
    np.savez(os.path.join(NEW_MODELS, manifest["c15a"]["h00"]["file"]),      # the format of h00.save_h00
             **{k: np.asarray(v) for k, v in h00_model.items()})
    json.dump(dict(manifest, members=new, smoke=SMOKE), open(os.path.join(NEW_MODELS, "manifest.json"), "w"), indent=1)
""")

md("""
## 4b. Modo `predict`: cargar los pesos fp16 de `models/`

Para cada miembro se verifica el sha256 del archivo, se ejecuta la misma preparación de entradas de
`train/exp/unet.py` (interpolación bilineal del GFS a 3 km, base con sesgo medio, normalización, canales estáticos
del DEM), se comprueba que la normalización recalculada coincide con `models/norm_stats.npz`, se cargan los pesos
y se usa la función `predict` de `unet.py`. Para C17b y C15a se carga el modelo de las 00 UTC de `models/h00_full.npz` y se
compara con su reajuste desde la data oficial; para C1 y C10, la corrección de viento de las 00 UTC usa los
coeficientes guardados en `models/windfix00.npy`, verificados contra el ajuste recalculado con `t8_eval.wind_map`.
""")

code("""
if MODE == "predict":
    norm = np.load(os.path.join(MODELS, "norm_stats.npz"))
    for f, sha in manifest["files"].items():
        assert R.sha256(os.path.join(MODELS, f)) == sha, f"{f}: sha256 mismatch"
    torch.set_num_threads(os.cpu_count())
    P_sum = None
    t0 = time.time()
    for k, m in enumerate(members):
        path = os.path.join(MODELS, m["file"])
        assert R.sha256(path) == m["sha256"], f"{m['name']}: sha256 mismatch"
        ref = {key: norm[f"{m['variant']}/{key}"] for key in R.NORM_KEYS}
        x, _ = R.predict_member(ROOT, m["args"], path, OUT, ref_norm=ref)
        P_sum = x if P_sum is None else P_sum + x
        msg = f"[{k + 1}/{len(members)}] {m['name']} ({time.time() - t0:.0f}s)"
        saved = os.path.join("train", "exp", "out", f"{m['name']}_test.npy")   # only in the development repo
        if os.path.exists(saved):
            dif = np.abs(x - np.load(saved).astype(np.float32)).max((0, 1, 2))
            msg += " | max|fp16 - saved fp32 run| " + str(dict(zip(VARS, dif.round(4).tolist())))
        print(msg, flush=True)
    T_UNET = time.time() - t0
    gc.collect()
    if RIDGES:
        import h00 as H
        h00_model = H.load_h00(os.path.join(MODELS, manifest["c15a"]["h00"]["file"]))      # the same file for C17b
        refit = R.fit_h00(d)
        print("00 UTC model: max |saved - refit from the official data| =", R.h00_agreement(h00_model, refit))
        del refit
    else:
        windfix = R.fit_windfix(d)
        W = np.load(os.path.join(MODELS, "windfix00.npy"))
        assert np.allclose(R.windfix_weights(windfix), W, rtol=1e-6, atol=1e-8), "00 UTC fix differs from models/"
        R.use_windfix_weights(windfix, W)
        if TARGET == "C10":
            pca_mu, pca_V = R.load_pca(os.path.join(MODELS, manifest["pca"]["file"]))
""")

md("""
## 5. Ensamble de U-Nets

El ensamble **ens20** es el promedio simple de los miembros, sin pesos ajustados al leaderboard (no se recorta antes
de mezclar).
""")

code("""
ENS = P_sum / len(members)
del P_sum
print("ens20 test means", dict(zip(VARS, ENS[hours(d["tte"]) % 3 == 0].mean((0, 1, 2)).round(3).tolist())))
""")

md("""
## 5a. C29u · UL: U-Nets entrenadas con L1 y luego MSE, y la mitad ens20 del slot (solo `TARGET = "C29u"` o `"C29um2"`)

Las 6 redes **UL** (semillas 0 a 5, toda la data) son el miembro **F64** de ens20 (`unet.py --lags=-2,-1,0,1,2
--target bias --width 64 --epochs 35`, lr 2e-3, wd 1e-2, dropout 0.1, ruido 0.05, batch 32, lectura con pesos EMA
0.999) con una sola diferencia: se entrenaron con una **pérdida L1 (error absoluto medio del residuo normalizado) en
las épocas 1–26 y luego con la MSE de ens20 en las épocas 27–35** (`train/exp/t92/unet92.py --split full
--l1-epochs 26`, en una T4 de Colab privada, ~14 min por semilla; los archivos se pasaron byte a byte al dataset
privado de Kaggle `rodrigopiantoanton/bh-t92-cfull`). La opción `--l1-epochs` solo cambia la pérdida del
entrenamiento: el notebook comprueba sobre el código que `unet92.py` (copia byte a byte en `train/nb/c29u/`, sha256
verificado contra el manifest) es exactamente `unet.py` más los bloques de T92 (la opción y su validación, la pérdida
y el historial dentro del bucle de entrenamiento, y los argumentos del json), ninguno en la preparación de entradas,
la red o `predict`. Por eso UL se predice con el mismo camino de `unet.py` que los miembros de ens20 (sección 4b:
sha256 de cada peso, normalización comparada con `models/norm_stats.npz`, predicción guardada en float16), y cada
semilla se compara con su predicción en GPU guardada junto a los pesos (sha256 verificado contra el manifest).
Control: la diferencia media |UL − ens20| por variable debe ser la de la corrida original (manifest).

La mitad ens20 del slot de C29u y C29um2 es `ens20u = 0.5 · ens20 + 0.5 · UL`, con UL el promedio float32 de las 6
semillas en las horas evaluadas, para las 4 variables (`train/exp/t92/t92_build.py`, paso 4). El slot con ens20 solo
(el de C19) se conserva para calcular `D_v` de C29um2 (sección 7g). En modo `train` se ejecuta
`train/nb/c29u/unet92.py` con los argumentos y las semillas fijas del manifest (requiere GPU, ~14 min por semilla en
una T4) y se usa la predicción del test que guarda cada corrida.
""")

code("""
if ENS_UL:
    import c29u_repro as C29R
    t0 = time.time()
    for f, sha in C29U["code"]["copies_sha256"].items():       # byte copy of train/exp/t92/unet92.py
        assert R.sha256(f) == sha, f"{f}: sha256 differs from the manifest"
    print("unet92.py = unet.py + only the T92 hunks:", C29R.same_inference_code(ROOT))
    UC = C29U["ul"]
    F64 = next(m for m in manifest["members"] if m["name"] == "F64_s0")["args"]
    assert {k: v for k, v in UC["args"].items() if k != "l1_epochs"} == {k: v for k, v in F64.items() if k not in ("name", "seed")}
    assert UC["args"]["l1_epochs"] == 26 and R.variant(UC["args"]) == UC["variant"] == "plain", UC["args"]
    if MODE == "train":
        UL_FILES = C29R.train_ul(ROOT, UC["args"], UC["seeds"], os.path.join(OUT, "ul"), smoke=SMOKE)
    else:
        UL_FILES = C29R.find_ul(ROOT, MODELS, UC["files"])
    print("UL weights:", UL_FILES)
    torch.set_num_threads(os.cpu_count())
    sc = hours(d["tte"]) % 3 == 0
    UL_SEEDS = []
    for (f, path), s in zip(UL_FILES.items(), UC["seeds"]):
        assert f == f"{C29R.ul_name(s)}.pt", (f, s)
        saved = path[: -len(".pt")] + "_test.npy"             # the training run's own float16 test prediction
        if MODE == "train":
            x = np.load(saved).astype(np.float32)
            msg = f"{f}: trained"
        else:
            ref = {key: norm[f"{UC['variant']}/{key}"] for key in R.NORM_KEYS}
            x, _ = R.predict_member(ROOT, dict(UC["args"], name=C29R.ul_name(s), seed=s), path, OUT, ref_norm=ref)
            msg = f"{f}: {time.time() - t0:.0f}s"
        x = x[sc]
        msg += " | test means " + str(dict(zip(VARS, x.mean((0, 1, 2)).round(3).tolist())))
        if MODE == "predict" and os.path.exists(saved):
            assert R.sha256(saved) == UC["test_sha256"][os.path.basename(saved)], saved
            dif = np.abs(x - np.load(saved)[sc].astype(np.float32))
            msg += " | max|CPU - saved GPU run| " + str(dict(zip(VARS, dif.max((0, 1, 2)).round(4).tolist())))
            msg += " | mean " + str(dict(zip(VARS, dif.mean((0, 1, 2)).round(6).tolist())))
        print(msg, flush=True)
        UL_SEEDS.append(x)
    UL6 = np.mean(UL_SEEDS, axis=0)                             # float32 mean of the float16 seed predictions
    del UL_SEEDS
    du = UL6.astype(np.float64) - ENS[sc].astype(np.float64)
    du_abs = np.abs(du).mean((0, 1, 2))
    print("UL - ens20: mean", du.mean((0, 1, 2)).round(5).tolist(), "| mean abs", du_abs.round(5).tolist(),
          "| original run", np.round(UC["minus_ens_mean"], 5).tolist(), np.round(UC["minus_ens_mean_abs"], 5).tolist())
    if MODE == "predict" and not SMOKE:                         # retrained nets (and a 1-member smoke ens) differ
        assert np.allclose(du_abs, UC["minus_ens_mean_abs"], rtol=0, atol=2e-3), du_abs
    del du
    ENS_U = np.full(ENS.shape, np.nan)                          # float64, as t92_build.py: 0.5 ENS + 0.5 UL6
    ENS_U[sc] = C29U["ens_half"]["ens20"] * ENS[sc].astype(np.float64) + C29U["ens_half"]["ul"] * UL6
    del UL6; gc.collect()
    T_UL = time.time() - t0
    print(f"UL {T_UL / 60:.1f} min | C29u ens20 half test means", dict(zip(VARS, ENS_U[sc].mean((0, 1, 2)).round(3).tolist())))
""")

md("""
## 5b. C18a · Da: U-Nets de doble malla y slot U-Net (solo `TARGET = "C18a"`, `"C19"`, `"C20d"`, `"C20dm"`, `"C26"`, `"C26m2"`, `"C28l"`, `"C28lm2"`, `"C29u"` o `"C29um2"`)

**Da** (`train/exp/t46/dualnet.py --single-head --split full`) es la U-Net residual de `unet.py` (misma entrada fina
en la malla WRF de 70×35: GFS interpolado con lags −2…+2, sesgo medio por hora y celda, 7 canales del terreno,
armónicos de la hora y 8 mapas estáticos aprendidos) más una **rama gruesa** sobre la malla GFS completa de 17×13
(las 4 variables con lags −2…+2, más divergencia, vorticidad y punto de rocío calculados en esa malla). Esa rama
tiene un campo receptivo de toda la malla (incluidas las 181 celdas del margen alrededor del dominio WRF), se lleva a
la malla WRF con `grid_sample` y se concatena en el cuello de botella y en el primer nivel del decodificador. Una
sola cabeza de salida para todas las horas; todas las horas de entrenamiento entran en la pérdida. 8.8 M de
parámetros, 40 épocas, AdamW, OneCycle, lr 1e-3, lectura con pesos EMA 0.999, como `unet.py`.

Se entrenaron 3 semillas (0, 1, 2) con toda la data en un notebook privado de Kaggle con GPU
(`rodrigopiantoanton/bh-t52-da`, 16 min con 2× T4). En modo `predict` se cargan sus pesos (sha256 verificado) y se
predicen las horas evaluadas del test en CPU con el camino de predicción de `dualnet.py` (`train/nb/da_repro.py`);
cada semilla se guarda en float16, como en el experimento, y se compara con la predicción en GPU guardada junto a los
pesos. En modo `train` se ejecuta `dualnet.py` con los argumentos y las semillas del manifest (requiere GPU).

`Da` es el promedio de las 3 semillas y el **slot U-Net** de C18a es `0.5 · ens20 + 0.5 · Da`; en todo lo demás C18a
es C17b (`train/exp/t52/t52_build.py`). C19, C20d, C20dm, C26 y C26m2 usan el mismo slot.

**C28l y C28lm2 · DaL.** Las 3 redes **DaL** (semillas 0, 1 y 2, toda la data) son Da con una sola diferencia: se
entrenaron con una **pérdida L1 (error absoluto medio del residuo normalizado) en las épocas 1–30 y luego con la MSE
de Da en las épocas 31–40** (`train/exp/t90/dualnet90.py --single-head --split full --l1-epochs 30`, en el notebook
privado de Kaggle `rodrigopiantoanton/bh-t90-full`, 16 min con 2× T4). La opción `--l1-epochs` solo cambia la
pérdida del entrenamiento: el notebook comprueba sobre el código que la red, `make_batch` y `predict` de
`dualnet90.py` (copia byte a byte en `train/nb/c28l/`, sha256 verificado contra el manifest) son los de `dualnet.py`,
y predice DaL con las mismas entradas preparadas para Da (`train/nb/da_repro.py`, sha256 de cada peso verificado,
float16 por semilla y comparación con la predicción en GPU guardada junto a los pesos). Control: la diferencia media
|DaL − Da| por variable debe ser la de la corrida original (manifest). El slot de C28l y C28lm2 es
`0.5 · ens20 + 0.5 · DaL`; el slot con Da (el de C19) se conserva solo para calcular `D_v` de C28lm2 (sección 7g),
como en `train/exp/t90/t90_build.py`. En modo `train` se ejecuta `train/nb/c28l/dualnet90.py` con los argumentos y
las semillas fijas del manifest (requiere GPU, ~16 min por semilla en una T4).

**C29u y C29um2.** Usan las mismas 3 redes DaL, y su slot es `0.5 · ens20u + 0.5 · DaL`, con la mitad
`ens20u = 0.5 · ens20 + 0.5 · UL` de la sección 5a en lugar de ens20 (`train/exp/t92/t92_build.py`, paso 4).
""")

code("""
if DA_SLOT:
    import da_repro as DR
    t0 = time.time()
    DAC = C18["da"]
    if MODE == "train":
        DA_FILES = DR.train_da(ROOT, DAC["args"], DAC["seeds"], os.path.join(OUT, "da"), smoke=SMOKE)
    else:
        DA_FILES = DR.find_da(ROOT, MODELS, DAC["files"])
    print("Da weights:", DA_FILES)
    torch.set_num_threads(os.cpu_count())
    sc = hours(d["tte"]) % 3 == 0
    G_DA = DR.prepare(ROOT, d, DAC["args"])
    DA_SEEDS = []
    for f, path in DA_FILES.items():
        x, secs = DR.predict_da(G_DA, path, sc)
        msg = f"{f}: {secs:.0f}s on {G_DA['dev']} | test means " + str(dict(zip(VARS, x.mean((0, 1, 2)).round(3).tolist())))
        saved = path[: -len(".pt")] + "_test_scored.npy"          # the training run's own GPU prediction
        if MODE == "predict" and os.path.exists(saved):
            dif = np.abs(x - np.load(saved).astype(np.float32))
            msg += " | max|CPU - saved GPU run| " + str(dict(zip(VARS, dif.max((0, 1, 2)).round(4).tolist())))
            msg += " | mean " + str(dict(zip(VARS, dif.mean((0, 1, 2)).round(6).tolist())))
        print(msg, flush=True)
        DA_SEEDS.append(x)
    if DA_L1:                                                   # C28l, C28lm2: the L1 -> MSE Da seeds (T90)
        import c28l_repro as C28R
        for f, sha in C28L["code"]["copies_sha256"].items():   # byte copy of train/exp/t90/dualnet90.py
            assert R.sha256(f) == sha, f"{f}: sha256 differs from the manifest"
        print("dualnet90.py code equal to dualnet.py:", C28R.same_inference_code(ROOT))
        LC = C28L["da_l1"]
        assert {k: LC["args"][k] for k in DAC["args"]} == DAC["args"] and LC["args"]["l1_epochs"] == 30, LC["args"]
        if MODE == "train":
            L1_FILES = C28R.train_l1(ROOT, LC["args"], LC["seeds"], os.path.join(OUT, "da_l1"), smoke=SMOKE)
        else:
            L1_FILES = C28R.find_l1(ROOT, MODELS, LC["files"])
        print("DaL weights:", L1_FILES)
        L1_SEEDS = []
        for f, path in L1_FILES.items():
            x, secs = DR.predict_da(G_DA, path, sc)              # same inputs and predict path as Da
            msg = f"{f}: {secs:.0f}s on {G_DA['dev']} | test means " + str(dict(zip(VARS, x.mean((0, 1, 2)).round(3).tolist())))
            saved = path[: -len(".pt")] + "_test_scored.npy"      # the training run's own GPU prediction
            if MODE == "predict" and os.path.exists(saved):
                assert R.sha256(saved) == LC["test_scored_sha256"][os.path.basename(saved)], saved
                dif = np.abs(x - np.load(saved).astype(np.float32))
                msg += " | max|CPU - saved GPU run| " + str(dict(zip(VARS, dif.max((0, 1, 2)).round(4).tolist())))
                msg += " | mean " + str(dict(zip(VARS, dif.mean((0, 1, 2)).round(6).tolist())))
            print(msg, flush=True)
            L1_SEEDS.append(x)
    del G_DA; gc.collect()
    DA = np.full_like(ENS, np.nan)
    DA[sc] = np.mean(DA_SEEDS, axis=0)                          # float32 mean of the float16 seed predictions
    del DA_SEEDS
    SLOT = (C18["slot"]["ens20"] * ENS + C18["slot"]["da"] * DA).astype(np.float32)
    if DA_L1:
        DAL = np.full_like(ENS, np.nan)
        DAL[sc] = np.mean(L1_SEEDS, axis=0)                     # float32 mean of the float16 seed predictions
        del L1_SEEDS
        dl = DAL[sc] - DA[sc]
        dl_abs = np.abs(dl).mean((0, 1, 2))
        print("DaL - Da: mean", dl.mean((0, 1, 2)).round(5).tolist(), "| mean abs", dl_abs.round(5).tolist(),
              "| original run", np.round(LC["minus_da_mean"], 5).tolist(), np.round(LC["minus_da_mean_abs"], 5).tolist())
        if MODE == "predict":                                   # retrained nets differ from the original run
            assert np.allclose(dl_abs, LC["minus_da_mean_abs"], rtol=0, atol=1e-3), dl_abs
        ENS_HALF = ENS_U if ENS_UL else ENS                    # C29u, C29um2: 0.5 ens20 + 0.5 UL (5a)
        SLOT_L1 = (C28L["slot"]["ens20"] * ENS_HALF + C28L["slot"]["da_l1"] * DAL).astype(np.float32)
        del DAL, dl, ENS_HALF
        if ENS_UL:
            assert C29U["slot"] == {"ens_half": C28L["slot"]["ens20"], "da_l1": C28L["slot"]["da_l1"]}, C29U["slot"]
            del ENS_U
        print(BASE, "U-Net slot test means", dict(zip(VARS, SLOT_L1[sc].mean((0, 1, 2)).round(3).tolist())))
    del DA; gc.collect()
    T_DA = time.time() - t0
    print(f"Da {T_DA / 60:.1f} min | U-Net slot test means", dict(zip(VARS, SLOT[sc].mean((0, 1, 2)).round(3).tolist())))
""")

md("""
## 6. Ridge FBn3 (solo `TARGET = "C17b"` o `"C15a"`)

FBn3 es una ridge **por píxel WRF** que predice las 4 variables a la vez como corrección del GFS interpolado. Sus
entradas son el GFS interpolado de las 4 variables con lags de −2 a +2 horas, 3 armónicos de la hora del día y las
3×3 celdas GFS crudas alrededor de la celda más cercana (4 variables, lags −1, 0, +1): 134 entradas. El λ de cada
variable se elige con los últimos 30 días de entrenamiento como validación interna y luego se reajusta con todas las
horas de entrenamiento. Se ejecuta `train/exp/fam2/fam_b.py` con los argumentos guardados en el manifest (~2 min con
4 núcleos de CPU); su predicción del test se guarda en float16, como en el experimento original. En C15a es un
miembro de zoo8; en C17b es la base sobre la que LightGBM corrige (sección 7c).
""")

code("""
if RIDGES:
    t0 = time.time()
    FBN3, fb_info = R.fit_fbn3(ROOT, manifest["c15a"]["fbn3"]["args"], os.path.join(OUT, "fam2"))
    T_FBN3 = time.time() - t0
    print("FBn3 lambda / n:", fb_info["lambda_over_n"], "| expected", manifest["c15a"]["fbn3"]["lambda_over_n"])
    saved = os.path.join("train", "exp", "out", "fam2", "FBn3_full_test.npy")      # only in the development repo
    if os.path.exists(saved):
        ref = np.load(saved).astype(np.float32); ref[..., 0] = np.clip(ref[..., 0], 0, 100)
        print("max |FBn3 refit - saved run|", dict(zip(VARS, np.abs(FBN3 - ref).max((0, 1, 2)).round(4).tolist())))
        del ref
""")

md("""
## 7. Ridges por hora: zoo8 (C15a) y zoo5 (C17b, C18a, C19, C20d, C20dm, C26, C26m2, C28l, C28lm2, C29u, C29um2)

Cada píxel WRF se asigna a su celda GFS más cercana; los píxeles de una misma celda (40 grupos) comparten una matriz
de diseño: las 4 variables GFS crudas en las 3×3 (o 5×5) celdas alrededor, en varios lags. Para cada hora evaluada
`h` se ajusta una ridge ponderada con todas las horas de entrenamiento, con peso `exp(−½ (Δh/σ)²)` según la distancia
a `h` (y, en dos variantes, un peso extra para los días recientes, `exp(−edad/30 días)`). El objetivo es la
corrección WRF − GFS interpolado de las 4 variables en todos los píxeles del grupo. Las 7 variantes
(`train/exp/t29/zoo.py`, `ZOO`):

| Miembro | σ (horas) | Vecindad | Lags (h) | Otros |
|---|---|---|---|---|
| HLa | 1 | 3×3 | −2…+2 | λ 0.1 |
| HLb | 2 | 3×3 | −2…+2 | λ 0.03 |
| HLc5 | 2 | 5×5 | −2…+2 | λ 0.1 |
| HLd_tau30 | 2 | 3×3 | −2…+2 | λ 0.1, recencia 30 días |
| HLg_lag6 | 2 | 3×3 | −6, −3, −1, 0, 1, 3, 6 | λ 0.1 |
| GLtau30 | una sola ridge para todas las horas, con 3 armónicos | 3×3 | −2…+2 | λ 0.03, recencia 30 días |
| HLf_lag0 | 2 | 3×3 | 0 | λ 0.03 |

No hay azar: se resuelve en float64 con `numpy.linalg.solve`, así que el reajuste es determinista (~3 min con 4
núcleos de CPU, ~12 min con 1 hilo; ~2.2 GB de RAM). **zoo8** (C15a) es el promedio con pesos iguales de estos 7
miembros y FBn3. **zoo5** (C17b) es el promedio con pesos iguales de HLc5, HLd_tau30, HLg_lag6, GLtau30 y HLf_lag0
(`zoo5` de `train/exp/t41/zoo5_full.py`); para C17b solo se ajustan esos 5.
""")

code("""
if TARGET == "C15a":
    t0 = time.time()
    ZOO8, zoo_secs = R.fit_zoo8(d, FBN3)
    T_ZOO = time.time() - t0
    del FBN3; gc.collect()
    sc = hours(d["tte"]) % 3 == 0
    print(f"zoo refit {T_ZOO / 60:.1f} min | zoo8 test means", dict(zip(VARS, ZOO8[sc].mean((0, 1, 2)).round(3).tolist())))
    saved = os.path.join("train", "exp", "out", "t29", "zoo8_full_test.npy")        # only in the development repo
    if os.path.exists(saved):
        print("max |zoo8 refit - saved run|", dict(zip(VARS, np.abs(ZOO8[sc] - np.load(saved)[sc]).max((0, 1, 2)).round(5).tolist())))
elif LGBR_ZOO5:
    t0 = time.time()
    ZOO5, zoo_secs = R.fit_zoo5(d)
    T_ZOO = time.time() - t0
    sc = hours(d["tte"]) % 3 == 0
    print(f"zoo5 refit {T_ZOO / 60:.1f} min | zoo5 test means", dict(zip(VARS, ZOO5[sc].mean((0, 1, 2)).round(3).tolist())))
    saved = os.path.join("train", "exp", "out", "t41", "zoo5_full_scored.npy")      # only in the development repo
    if os.path.exists(saved):
        ref = np.load(saved); ref[..., 0] = np.clip(ref[..., 0], 0, 100)
        print("max |zoo5 refit - saved run|", dict(zip(VARS, np.abs(ZOO5[sc] - ref).max((0, 1, 2)).round(5).tolist())))
        del ref
""")

md("""
## 7c. C17b · LGBr: LightGBM sobre FBn3 (solo `TARGET = "C17b"`, `"C18a"`, `"C19"`, `"C20d"`, `"C20dm"`, `"C26"`, `"C26m2"`, `"C28l"`, `"C28lm2"`, `"C29u"` o `"C29um2"`)

LGBr (`train/exp/t22b/t22b_lgb.py`) es un modelo LightGBM por variable que predice el residuo `WRF − FBn3` en cada
(hora, píxel). Sus 140 entradas: el GFS interpolado de las 4 variables en los lags −1, 0, +1; las 3×3 celdas GFS
crudas alrededor de la celda más cercana (4 variables, lags −1, 0, +1); la hora; 8 rasgos del terreno (altura,
diferencia con la altura media de la celda GFS, latitud, longitud, pendiente, orientación, TPI); la velocidad y
dirección del viento GFS; la corrección de FBn3 (`FBn3 − GFS`) y el sesgo medio por hora y píxel del entrenamiento.
`LGBr = FBn3 + residuo` (RH recortada a [0, 100]).

Se entrenó con 2.5 millones de pares (hora, píxel) al azar (semilla 0), con FBn3 *fuera de muestra* en el
entrenamiento (5 bloques de fechas, `train/exp/t23/ridge_oof.py`) para que LightGBM no aprenda de una ridge que ya
vio esas horas; el número de árboles se eligió con los últimos 12 días (parada temprana) y luego se reajustó con todo
el entrenamiento (RH 1897, T 1999, U 1259, V 1491 árboles de 127 hojas). Ese entrenamiento tarda ~90 min con 4 CPU,
así que en modo `predict` se cargan los 4 modelos guardados (`models/LGBr_full_*.txt`, sha256 verificado) y se
reusa el código de `t22b_lgb.py` (su preparación de datos y su función `feats`) con su mismo bucle de predicción.
En el test, `ridge_oof.py` usa la ridge ajustada con todas las horas de entrenamiento, que es exactamente el FBn3 de
la sección 6 (en el repositorio de desarrollo se comprueba que coinciden bit a bit). Solo se predicen las horas
evaluadas (~4 min con 4 núcleos, 31 min el notebook entero en una CPU de Kaggle).
""")

code("""
if LGBR_ZOO5:
    t0 = time.time()
    LG = C17["lgbr"]
    if MODE == "train":
        largs = dict(LG["train_args"], **({"rounds": 30, "rows": 200000, "es_rows": 20000} if SMOKE else {}))
        BOOSTERS = R.fit_lgbr(ROOT, largs, os.path.join(OUT, "fam2"), os.path.join(OUT, "t22b"))
    else:
        BOOSTERS = R.find_lgbr(ROOT, MODELS, LG["files"])
    print("LGBr boosters:", BOOSTERS)
    saved = os.path.join("train", "exp", "out", "t23", "FBn3oof_full.npz")          # only in the development repo
    if os.path.exists(saved):
        ref = np.load(saved)["P"][len(d["ttr"]):].astype(np.float32)
        print("max |FBn3 refit - test rows of the T23 ridge file used to train LGBr|",
              dict(zip(VARS, np.abs(FBN3 - ref).max((0, 1, 2)).round(5).tolist())))
        del ref
    LGBR = R.predict_lgbr(ROOT, d, FBN3, BOOSTERS, os.path.join(OUT, "t22b"))
    T_LGBR = time.time() - t0
    del FBN3; gc.collect()
    sc = hours(d["tte"]) % 3 == 0
    print(f"LGBr {T_LGBR / 60:.1f} min | LGBr test means", dict(zip(VARS, LGBR[sc].mean((0, 1, 2)).round(3).tolist())))
    saved = os.path.join("train", "exp", "out", "t22b", "LGBr_full_test.npy")      # only in the development repo
    if os.path.exists(saved) and MODE == "predict":
        ref = np.load(saved).astype(np.float32); ref[..., 0] = np.clip(ref[..., 0], 0, 100)
        print("max |LGBr - saved run|", dict(zip(VARS, np.abs(LGBR[sc] - ref[sc]).max((0, 1, 2)).round(5).tolist())))
        del ref
""")

md("""
## 7d. C19 · rollout AR, zoo5 no circular y distancia de cada día (solo `TARGET = "C19"`, `"C20d"`, `"C20dm"`, `"C26"`, `"C26m2"`, `"C28l"`, `"C28lm2"`, `"C29u"` o `"C29um2"`)

Las tres piezas de C19 se reajustan con la data oficial, sin azar (soluciones ridge en float64), con el mismo código
con que se construyó C19 en el notebook privado de Kaggle `rodrigopiantoanton/bh-t62-build`
(`train/exp/t62/t62_build.py`); `train/nb/c19/` tiene copias byte a byte de `t58_lib.py`, `t54_lib.py` (T58) y
`zoo43.py` (T43), y su sha256 se comprueba contra el manifest.

1. **AR** (`t58_lib.ar_member`, ~1 min). Por variable, la base son las 75 primeras componentes principales de los
   campos WRF de entrenamiento (centradas por píxel, divididas por la constante C_v de la métrica). El estado de
   cada hora es `z` (4 × 75); el modelo es `z_h = z_{h−1} + ridge([z_{h−1}, GFS proyectado en las 25 primeras
   componentes a las horas h−1, h, h+1, hora del día])`, entrenado con las transiciones horarias del mismo día.
   λ se elige haciendo el rollout de los últimos 14 días de entrenamiento (con un modelo ajustado con los días
   anteriores) y luego se reajusta con todo. En el test, cada día parte de la proyección del modelo de las 00 UTC
   y avanza hora a hora hasta las 21 UTC. Se comprueba que el λ elegido es el del manifest.
2. **zoo5 a1** (`zoo43.member43` modo a1, ~2 min). Las ridges HLc5, HLd_tau30, HLg_lag6 y HLf_lag0 se reajustan
   para las 03…21 UTC con pesos `exp(−½ (|hora − h|/σ)²)` sin dar la vuelta por medianoche y sin las filas de las
   00 UTC; GLtau30 es el de zoo5, y las 00 UTC se quedan con zoo5. Control incorporado: a las 09, 12 y 15 UTC el
   modo a1 selecciona las mismas filas que zoo5, así que zoo5 a1 debe ser igual a zoo5 a esas horas.
3. **Distancia `d` de cada día de test** (`t54_lib.mahalanobis`): el (U, V) medio del día del GFS interpolado sobre
   el dominio, en distancia de Mahalanobis a la nube de los días de entrenamiento. Se compara con las distancias
   guardadas en el manifest.
""")

code("""
if C19_PIECES:
    import c19_repro as C19R
    t0 = time.time()
    C19R.check_copies(ROOT, C19["code"]["copies_sha256"])
    ctx = C19R.context()
    AR, ar_info = C19R.rollout_test(ctx, d["tte"], ZOO5, h00_model)
    print("AR:", {k: ar_info[k] for k in ("lam", "basis_explained_var", "n_transitions", "missing_hours_in_rollout",
                                          "days_without_00", "scored_rows_filled_with_zoo5", "seconds")})
    assert ar_info["lam"] == C19["rollout"]["lam"], (ar_info["lam"], C19["rollout"]["lam"])
    ZOOA1, a1_info = C19R.zoo_a1(ctx, d["tte"], ZOO5)
    print("zoo5 a1:", a1_info)
    D_TEST, DAYS = C19R.gate_distance(ctx, d["ttr"], d["tte"])
    if not DRY_ZOO:                             # C20d refits its dry zoo member on the same context (section 7e)
        del ctx; gc.collect()
    assert DAYS == C19["gate"]["days"], "test days differ from the manifest"
    dd = float(np.abs(D_TEST - np.asarray(C19["gate"]["d_test"])).max())
    print("gate d per test day:", D_TEST.round(3).tolist(), f"| max |d - manifest| {dd:.2e}",
          "| days with d > d0:", int((D_TEST > C19["gate"]["d0"]).sum()))
    assert dd < 1e-3, dd
    T_C19 = time.time() - t0
    print(f"C19 pieces {T_C19 / 60:.1f} min")
""")

md("""
## 7e. C20d · miembro seco de zoo5 a1 (solo `TARGET = "C20d"`, `"C20dm"`, `"C26"`, `"C26m2"`, `"C28l"`, `"C28lm2"`, `"C29u"` o `"C29um2"`)

El 26 de mayo de 2024 empieza el régimen seco (la diferencia WRF − GFS de la RH cambia ese día) y julio, el mes del
test, es aún más seco. **DRY_tau10** reajusta las 5 ridges de zoo5 a1 (HLc5, HLd_tau30, HLg_lag6 y HLf_lag0 en el
modo a1, más GLtau30) con todos los días de entrenamiento y un peso extra por fila `e(t)`: 1 desde el 26 de mayo y
`exp(−(26 de mayo − t) / 10 días)` antes. Ese peso multiplica los pesos propios de cada ridge (gaussiana de la hora,
recencia); el diseño, la estandarización, la penalización y la solución son los mismos (`t66_lib.member66`, copia
byte a byte de `train/exp/t66/t66_lib.py` en `train/nb/c20d/`, sha256 verificado contra el manifest). DRY_tau10 es
el promedio de los 5 miembros (RH recortada a [0, 100]) y entra al slot de zoo como sexto miembro con el mismo peso:
`zoo = (5 · zoo5 a1 + DRY_tau10) / 6` en las 03–21 UTC; las 00 UTC se quedan con zoo5 a1. Es el bloque de
`train/exp/t66/t66_build.py` que construyó C20d en el notebook privado `rodrigopiantoanton/bh-t66-build`
(`train/nb/c20d_repro.py`). Control incorporado: el mismo ajuste con `e(t) = 1` debe dar exactamente zoo5 a1.
Sin azar (ridges en float64), ~2.5 min con 4 núcleos.
""")

code("""
if DRY_ZOO:
    import c20d_repro as C20R
    t0 = time.time()
    C19R.check_copies(ROOT, C20D["code"]["copies_sha256"])
    ZOO20D, dry_info = C20R.dry_zoo(ctx, d["tte"], ZOOA1, C20D["dry_zoo"]["config"])
    if not RH00:                                # C26 re-runs the rollout on the same context (section 7f)
        del ctx; gc.collect()
    print("C20d dry zoo:", dry_info)
    T_C20D = time.time() - t0
    print(f"C20d dry zoo member {T_C20D / 60:.1f} min")
""")

md("""
## 7f. C26 · modelo de las 00 UTC con `rh_phys` y rollout desde ese frame (solo `TARGET = "C26"`, `"C26m2"`, `"C28l"`, `"C28lm2"`, `"C29u"` o `"C29um2"`)

Se reajusta el modelo de las 00 UTC con `rh_phys=True` (`train/exp/t25/h00.py`, λ = 0.01·n, todos los frames de
las 00 UTC del entrenamiento): para la RH agrega `e = RH · es(T) / 100`, `es(T)`, `RH² / 100` y las 3×3 celdas GFS
de T; para T, U y V es el mismo modelo de la sección 4b (se comprueba en la sección 8). Luego se vuelve a correr el
rollout AR de la sección 7d partiendo de la proyección de ese modelo a las 00 UTC, con `rh_phys` también en el
modelo interno con que el rollout elige su λ (`t83_lib.ar_member83`, copia byte a byte de
`train/exp/t83/t83_lib.py` en `train/nb/c26/`, sha256 verificado contra el manifest), y reemplaza al AR de C19. Es
el bloque de `train/exp/t83/t83_build.py` que construyó C26 en el notebook privado `rodrigopiantoanton/bh-t83-build`
(`train/nb/c26_repro.py`). Controles: el λ elegido y la diferencia media con el AR de C19 por variable deben ser
los de la corrida original (manifest). Sin azar (ridges en float64), ~2 min con 4 núcleos.
""")

code("""
if RH00:
    import c26_repro as C26R
    t0 = time.time()
    C19R.check_copies(ROOT, C26["code"]["copies_sha256"])
    MDL_PHYS = C26R.h00_phys(ctx)                                   # 00 UTC model with rh_phys (RH used in section 8)
    AR26, ar26_info = C26R.rollout_phys(ctx, d["tte"], ZOO5, MDL_PHYS)
    del ctx; gc.collect()
    print("AR from the rh_phys 00 UTC frame:", {k: ar26_info[k] for k in ("lam", "rh_phys_inner", "missing_hours_in_rollout",
                                                                     "days_without_00", "scored_rows_filled_with_zoo5",
                                                                     "seconds")})
    assert ar26_info["lam"] == C26["rollout"]["lam"], (ar26_info["lam"], C26["rollout"]["lam"])
    sc = hours(d["tte"]) % 3 == 0
    dif = np.abs(AR26[sc] - AR[sc]).mean((0, 1, 2))
    print("mean |AR rh_phys - AR C19| (RH, T, U, V)", dif.round(5).tolist(), "| original run",
          np.round(C26["rollout"]["phys_minus_c19_AR_mean_abs"], 5).tolist())
    assert np.allclose(dif, C26["rollout"]["phys_minus_c19_AR_mean_abs"], rtol=0, atol=1e-3), dif
    AR = AR26                                                       # C26: the rollout from the new 00 UTC frame
    del AR26; gc.collect()
    T_C26 = time.time() - t0
    print(f"C26 00 UTC model and rollout {T_C26 / 60:.1f} min")
""")

md("""
## 7g. C20dm, C26m2, C28lm2 y C29um2 · `D_v`, la media del periodo de test (solo `TARGET = "C20dm"`, `"C26m2"`, `"C28lm2"` o `"C29um2"`)

`D_v` es, para cada hora evaluada (00, 03, …, 21 UTC) y cada píxel, la media sobre los 33 días de test de
`zoo5 a1 − slot U-Net` de la variable `v`, con los miembros de **C19** (no con el slot de zoo de C20d), como en
`train/exp/t63/t63_build.py`, `train/exp/t66/t66_build.py` y `train/exp/t83/t83_build.py`
(`train/nb/c20dm_repro.py`). No usa etiquetas: es una diferencia entre dos predicciones del test. Se calcula aquí,
antes de que la mezcla de la sección 8 libere los miembros, y se compara con las estadísticas de la corrida original
guardadas en el manifest (`<D, D>/N` y la media por variable; para C26m2, C28lm2 y C29um2 también la media de `D_RH`
a las 00 UTC y en las 03–21 UTC de T83). Para C28lm2 y C29um2 el slot U-Net de `D_v` es el de C19 (ens20 y Da, sin
DaL ni UL), igual que en `train/exp/t90/t90_build.py` y `train/exp/t92/t92_build.py`, así que `D_v` es el mismo de
C26m2. El desplazamiento se aplica en la sección 10, sobre C20d, C26, C28l o C29u ya escrita.
""")

code("""
if SHIFT:
    import c20dm_repro as C20M
    from common import find
    SH = (C20DM if TARGET == "C20dm" else C26M2 if TARGET == "C26m2" else C28LM2 if TARGET == "C28lm2"
          else C29UM2)                                           # only the target's recipe exists
    D_SHIFT, n_days = C20M.period_mean_d(ZOOA1, SLOT, d["tte"])   # SLOT: the C19 slot (with Da) for every target
    _ids = pd.read_csv(find("sample_submission.csv"))["id"]
    _drow = C20M.d_rows(D_SHIFT, _ids, d["tte"])
    D_STATS = C20M.d_stats(_drow)
    print("D over", n_days, "test days | <D, D>/N and mean D:", json.dumps(D_STATS))
    for v, s in SH["D"]["stats_t63"].items():
        for k in ("DD_over_N", "mean_D"):
            print(f"  {v} {k}: {D_STATS[v][k]:.6f} | T63 {s[k]:.6f}")
            assert abs(D_STATS[v][k] - s[k]) <= 1e-3 * max(1.0, abs(s[k])), (v, k, D_STATS[v][k], s[k])
    if TARGET in ("C26m2", "C28lm2", "C29um2"):
        D_STATS83 = C26R.d_stats83(_drow, C26R.row_hours(_ids, d["tte"]))
        for k, s in SH["D"]["stats_t83"].items():
            print(f"  {k}: {D_STATS83[k]:.6f} | T83 {s:.6f}")
            assert abs(D_STATS83[k] - s) <= 1e-3 * max(1.0, abs(s)), (k, D_STATS83[k], s)
    del _ids, _drow
""")

md("""
## 8. Mezcla y modelo de las 00 UTC (solo `TARGET = "C29um2"`, `"C29u"`, `"C28lm2"`, `"C28l"`, `"C26m2"`, `"C26"`, `"C20dm"`, `"C20d"`, `"C19"`, `"C18a"`, `"C17b"` o `"C15a"`)

En cada hora evaluada, en C17b `mezcla = w_ens · ens20 + w_zoo5 · zoo5 + w_LGBr · LGBr` con los pesos por variable de
la tabla de arriba; en C18a es la misma mezcla con el slot U-Net (`0.5 · ens20 + 0.5 · Da`) en el lugar de ens20; en
C15a `mezcla = 0.60 · ens20 + 0.40 · zoo8` (la RH se recorta a [0, 100]). El modelo de las 00 UTC
(`train/exp/t25/h00.py`) es una ridge por píxel y por variable ajustada solo con los frames de las 00 UTC del
entrenamiento: entradas = las 4 variables GFS interpoladas + las 3×3 celdas GFS crudas de la misma variable, en el
mismo instante (λ = 0.01·n). A las 00 UTC, `final = α · modelo00 + (1 − α) · mezcla`, con los α del manifest
(RH 0.5615, T 0.974, U 0.9719, V 0.9602, elegidos en la validación de junio para C13h). Al final la RH se recorta a
[0, 100]. Es el mismo camino (`assemble` de `train/exp/t22d/t22d_build.py`) con el que `train/exp/t41/t41_build.py`
construyó C17b, `train/exp/t52/t52_build.py` construyó C18a y `train/exp/t29/t29_build.py` construyó C15a; para C17b
y C18a se usan los coeficientes guardados en el manifest (8 horas × 4 variables × [slot U-Net, zoo5, LGBr, modelo00]).

En C19 los coeficientes de C17b se extienden a [slot U-Net, zoo5 a1, LGBr, AR, modelo00]: el peso de AR de cada
variable (RH 0.15, T 0.15, U 0, V 0.10) se quita en proporción a los otros slots, y a las 00 UTC se multiplica por
(1 − α). Luego, para U y V, cada día con `d > 1.5` suma `s · (zoo5 a1 − slot U-Net)` con
`s = min(w0_slot, 0.12 · (d − 1.5))` (por (1 − α) a las 00 UTC), es decir, pasa ese peso del slot U-Net a zoo5 a1
(`train/exp/t62/t62_build.py`). Se comprueba que los coeficientes coinciden con los guardados en el manifest.
C20d usa los mismos coeficientes y la misma compuerta, con el slot de zoo de la sección 7e en lugar de zoo5 a1
(`train/exp/t66/t66_build.py`). C20dm arma aquí C20d; su desplazamiento se suma en la sección 10.

C26 usa el slot de zoo de C20d, el AR de la sección 7f y, a las 00 UTC, la RH del modelo con `rh_phys` (T, U y V
del modelo de siempre, comprobado). Sus coeficientes son los de C19 salvo la fila de la RH a las 00 UTC:
`[slot U-Net, zoo, LGBr, AR, modelo00]` = `(1 − 0.7049) · [w_slot + w_zoo, 0, 0, w_AR]` y α_RH = 0.7049, con `w` los
pesos de C19 sin el modelo de las 00 UTC (`train/exp/t83/t83_build.py`); se comparan con el manifest. La compuerta
de U y V es la misma de C19. C26m2 arma aquí C26; su desplazamiento se suma en la sección 10.

C28l es exactamente C26 con el slot U-Net de la sección 5b `0.5 · ens20 + 0.5 · DaL` en lugar de
`0.5 · ens20 + 0.5 · Da`: mismos coeficientes, mismo modelo de las 00 UTC, mismo AR, y la compuerta de U y V pasa
peso de este nuevo slot a zoo (`train/exp/t90/t90_build.py`). C28lm2 arma aquí C28l; su desplazamiento se suma en la
sección 10.

C29u es exactamente C28l con el slot U-Net de la sección 5b `0.5 · ens20u + 0.5 · DaL` (con
`ens20u = 0.5 · ens20 + 0.5 · UL`, sección 5a): mismos coeficientes, mismo modelo de las 00 UTC, mismo AR, y la
compuerta de U y V pasa peso de este nuevo slot a zoo (`train/exp/t92/t92_build.py`). C29um2 arma aquí C29u; su
desplazamiento se suma en la sección 10.
""")

code("""
if TARGET == "C17b":
    H0 = R.predict_h00(h00_model, d)
    P = R.assemble_coef([ENS, ZOO5, LGBR], C17["coef"], H0, d["tte"])
    del ZOO5, LGBR, H0
    print("C17b test means", dict(zip(VARS, P[hours(d["tte"]) % 3 == 0].mean((0, 1, 2)).round(3).tolist())))
elif TARGET == "C18a":
    H0 = R.predict_h00(h00_model, d)
    P = R.assemble_coef([SLOT, ZOO5, LGBR], C17["coef"], H0, d["tte"])      # the C17b coefficients (t52_build.py)
    del SLOT, ZOO5, LGBR, H0
    print("C18a test means", dict(zip(VARS, P[hours(d["tte"]) % 3 == 0].mean((0, 1, 2)).round(3).tolist())))
elif C19_PIECES:
    H0 = R.predict_h00(h00_model, d)
    if RH00:                                                    # C26, C26m2, C28l, C28lm2, C29u, C29um2: RH of the rh_phys 00 UTC model (7f)
        H0, h00rh_info = C26R.h00_rh(R, H0, MDL_PHYS, d)
        del MDL_PHYS
        print("C26 00 UTC RH model:", h00rh_info, "| original run: RH mean diff",
              C26["h00_rh"]["phys_minus_c15a_h00_RH_mean"], "mean abs", C26["h00_rh"]["phys_vs_c15a_h00_RH_mean_abs"])
        assert abs(h00rh_info["phys_minus_H0_RH_mean"] - C26["h00_rh"]["phys_minus_c15a_h00_RH_mean"]) < 1e-3, h00rh_info
    w_R = [C19["rollout"]["w_R"][v] for v in VARS]
    ZSLOT = ZOO20D if DRY_ZOO else ZOOA1                        # C20d, C20dm, C26, C26m2, C28l, C28lm2: zoo slot with the dry member
    if DA_L1:                                                   # C28l, C28lm2, C29u, C29um2: the slot with DaL (5b); the gate acts on it
        SLOT = SLOT_L1
        del SLOT_L1
    if RH00:
        P, gate_info = C26R.assemble_c26(R, SLOT, ZSLOT, LGBR, AR, C17["coef"], w_R, C26["h00_rh"]["alpha_rh"],
                                         C19["gate"]["kappa"], C19["gate"]["d0"], H0, d["tte"], D_TEST, DAYS)
        assert np.allclose(gate_info["coef_c19"], C19["coef"], rtol=0, atol=1e-12), "C19 coefficients differ from the manifest"
        coef26 = np.array(C19["coef"], np.float64)
        coef26[0, 0] = C26["coef_00UTC_RH"]
        assert np.allclose(gate_info["coef"], coef26, rtol=0, atol=1e-12), "C26 coefficients differ from the manifest"
        print("C26 coefficients at 00 UTC for RH [slot, zoo, LGBr, AR, h00]:", np.round(gate_info["coef"][0][0], 6).tolist())
    else:
        P, gate_info = C19R.assemble_c19(R, SLOT, ZSLOT, LGBR, AR, C17["coef"], w_R, C19["gate"]["kappa"],
                                         C19["gate"]["d0"], H0, d["tte"], D_TEST, DAYS)
        assert np.allclose(gate_info["coef"], C19["coef"], rtol=0, atol=1e-12), "C19 coefficients differ from the manifest"
    del SLOT, ZOO5, ZOOA1, ZSLOT, LGBR, AR, H0
    if DRY_ZOO:
        del ZOO20D
    print("gate: days with d > d0", gate_info["n_days_d_gt_d0"], "| mean shift on the scored rows (RH, T, U, V)",
          np.round(gate_info["mean_shift_scored"], 5).tolist())
    print(BASE, "test means",
          dict(zip(VARS, P[hours(d["tte"]) % 3 == 0].mean((0, 1, 2)).round(3).tolist())))
elif TARGET == "C15a":
    C15 = manifest["c15a"]
    H0 = R.predict_h00(h00_model, d)
    alpha = [C15["alpha00"][v] for v in VARS]
    P = R.assemble([ENS, ZOO8], [C15["weights"]["ens20"], C15["weights"]["zoo8"]], H0, d["tte"], alpha)
    del ZOO8, H0
    print("C15a test means", dict(zip(VARS, P[hours(d["tte"]) % 3 == 0].mean((0, 1, 2)).round(3).tolist())))
""")

md("""
## 9. C1 y C10 · corrección de viento a las 00 UTC (solo `TARGET = "C1"` o `"C10"`)

En las submissions anteriores, solo a las 00 UTC, U y V = 0.5 · ensamble + 0.5 · un mapa lineal por píxel del viento
GFS interpolado (`t8_eval.wind_map`); al final la humedad relativa se recorta a [0, 100].
""")

code("""
if TARGET in ("C1", "C10"):
    P = R.finish(ENS.copy(), d, windfix, manifest["windfix_alpha"])
    print("C1 test means", dict(zip(VARS, P.mean((0, 1, 2)).round(3).tolist())))
""")

md("""
## 9b. Proyección PCA (solo `TARGET = "C10"`)

Con los 2935 campos WRF horarios de entrenamiento se calcula, para cada variable, el campo medio por píxel y las
componentes principales de los campos centrados (2450 píxeles). Cada campo predicho se reemplaza por su proyección
sobre las 75 primeras: `P_k = mu + (P − mu) · V_k · V_kᵀ`; luego la humedad relativa se recorta a [0, 100]. El código
es `Proj` de `train/exp/t12_pca.py`, con el que se eligió k = 75 en dos validaciones temporales (junio y mayo:
+0.0019 y +0.0018). No usa etiquetas del test ni del leaderboard.

En modo `predict` se usa la base guardada en `models/pca_k75.npz` (así el resultado no depende de la librería de
álgebra lineal) y se comprueba que coincide con la base recalculada desde la data oficial.
""")

code("""
if TARGET == "C10":
    fit_mu, fit_V = R.fit_pca(d, manifest["pca"]["k"])
    if MODE == "train":
        pca_mu, pca_V = fit_mu, fit_V
    cos = R.pca_agreement(pca_V, fit_V)
    print("PCA basis vs recomputed: max|mu diff|", float(np.abs(pca_mu - fit_mu).max()),
          "| min cos of principal angles", dict(zip(VARS, np.round(cos, 8).tolist())))
    if min(cos) < 0.999:
        print("WARNING: the recomputed basis differs from the saved one; the saved basis is used")
    del fit_mu, fit_V
    P = R.apply_pca(P, d["tte"], pca_mu, pca_V)
    print("C10 test means", dict(zip(VARS, P.mean((0, 1, 2)).round(3).tolist())))
elif TARGET == "C1":
    print("TARGET = C1: no PCA projection")
""")

md("""
## 10. `submission.csv`

Se escribe con el mismo formato que `sample_submission.csv` (ids `AAAAMMDDHH_fila_columna`, solo horas evaluadas)
y se verifican columnas, número de filas, ids y ausencia de NaN.

Para C20dm, primero se escribe C20d (`submission_C20d.csv`, que queda como salida) y, sobre esos valores ya
redondeados, se suma `λ_RH · D_RH` y `λ_V · D_V` (constantes ajustadas con sondas del leaderboard público, T63);
luego se redondea a 3 decimales y la RH se recorta a [0, 100], igual que en `train/exp/t66/t66_build.py`.
Para C26m2 es igual sobre C26 (`submission_C26.csv`), pero λ_RH se aplica solo en las 03–21 UTC (0 a las 00 UTC),
igual que en `train/exp/t83/t83_build.py`; las mismas constantes ajustadas con sondas del leaderboard público.
Para C28lm2 es igual que C26m2 sobre C28l (`submission_C28l.csv`), con el mismo `D_v` y las mismas constantes
ajustadas con sondas del leaderboard público (sin la parte de RH a las 00 UTC), igual que en
`train/exp/t90/t90_build.py`.
Para C29um2 es igual que C28lm2 sobre C29u (`submission_C29u.csv`), con el mismo `D_v` y las mismas constantes
ajustadas con sondas del leaderboard público (sin la parte de RH a las 00 UTC), igual que en
`train/exp/t92/t92_build.py`.
""")

code("""
SUB = os.path.join(OUT, "submission.csv")
if SHIFT:
    SUB_BASE = os.path.join(OUT, f"submission_{BASE}.csv")
    write_submission(P, d["tte"], SUB_BASE)
    base_sub = pd.read_csv(SUB_BASE)
    D_ROW = C20M.d_rows(D_SHIFT, base_sub["id"], d["tte"])
    if TARGET == "C20dm":
        shift_sub, rh_clip = C20M.shifted(base_sub, D_ROW, C20DM["lam"])
    else:                                        # C26m2, C28lm2, C29um2: per-row lambdas, RH not shifted at 00 UTC
        LAM_ROWS = C26R.lam_rows_c26m2(SH["lam"], C26R.row_hours(base_sub["id"], d["tte"]))
        shift_sub, rh_clip = C26R.shifted(base_sub, D_ROW, LAM_ROWS)
        del LAM_ROWS
    shift_sub.to_csv(SUB, index=False)
    print(TARGET, "=", BASE, "+ lambda D:", SH["lam"], "| RH values clipped", rh_clip, "| original run", SH["RH_clip"],
          "| mean shift", {v: round(float((shift_sub[v] - base_sub[v]).mean()), 5) for v in VARS})
    del base_sub, shift_sub, D_ROW, D_SHIFT
else:
    write_submission(P, d["tte"], SUB)
checks = R.check_submission(SUB)
print(SUB, checks, R.sha256(SUB))
assert all(checks.values())
times = {"unet_predict_min": globals().get("T_UNET"), "fbn3_min": globals().get("T_FBN3"), "zoo_min": globals().get("T_ZOO"),
         "lgbr_min": globals().get("T_LGBR"), "da_min": globals().get("T_DA"), "c19_min": globals().get("T_C19"),
         "c20d_min": globals().get("T_C20D"), "c26_min": globals().get("T_C26"), "ul_min": globals().get("T_UL")}
print("minutes:", {k: round(v / 60, 1) for k, v in times.items() if v is not None},
      f"| total {(time.time() - T_START) / 60:.1f} min")
""")

md("""
## 11. Comparación con la submission original (opcional)

Solo si existe el CSV original (`train/exp/t92/out/bh-t92-build/out/C29u.zip` o `C29um2.zip`,
`train/exp/t90/out/bh-t90-build/out/C28l.zip` o `C28lm2.zip`,
`train/exp/t83/out/bh-t83-build/out/C26.zip` o `C26m2.zip`,
`train/exp/t66/out/bh-t66-build-add_tau10/out/C20d.zip` o `C20dm.zip`, `train/exp/t62/out/bh-t62-build/out/C19.zip`, `train/exp/out/cands/C18a.zip`, `C17b.csv`, `C15a.csv`, `C10.csv` o
`C1.csv`, en el repositorio de desarrollo, o `<TARGET>.csv` / `<TARGET>.zip` en un input de Kaggle, p. ej. un dataset
privado de referencia o la salida del notebook privado `bh-t92-build` para C29u y C29um2, `bh-t90-build` para C28l y
C28lm2, `bh-t83-build` para C26 y C26m2, `bh-t66-build` para C20d y C20dm o `bh-t62-build` para C19; para C29um2,
C29u, C28lm2, C28l, C26m2, C26, C20dm, C20d, C19,
C18a, C17b y C15a se verifica antes su sha256 contra el manifest). Con C20dm también se compara
`submission_C20d.csv` con C20d, con C26m2, `submission_C26.csv` con C26, con C28lm2, `submission_C28l.csv` con
C28l, y con C29um2, `submission_C29u.csv` con C29u. Las redes Da, DaL y UL se predicen en CPU y se guardan en float16, así que pueden diferir de la corrida original en
GPU en un paso de float16 en unos pocos valores. Los pesos en fp16 producen
diferencias muy pequeñas respecto al CSV original, que se generó con los pesos en fp32 (del orden de un paso de
float16 de un miembro). El resultado se guarda también en `OUT/compare_<TARGET>.json`.
""")

code("""
KEY = TARGET.lower()
REF_SHA = (R.load_recipe(ROOT, manifest, KEY).get(f"{KEY}_csv_sha256")
           if KEY in ("c29um2", "c29u", "c28lm2", "c28l", "c26m2", "c26", "c20dm", "c20d", "c19", "c18a", "c17b", "c15a")
           else None)
REF_EXTRA = ([R.load_recipe(ROOT, manifest, KEY)["reference"]]
             if KEY in ("c29um2", "c29u", "c28lm2", "c28l", "c26m2", "c26", "c20dm", "c20d", "c19") else [])
COMPARE = [(TARGET, SUB, REF_SHA, REF_EXTRA)]
if SHIFT:                                        # the C20d / C26 / C28l / C29u written on the way (section 10)
    BK = BASE.lower()
    COMPARE.append((BASE, SUB_BASE, R.load_recipe(ROOT, manifest, BK)[f"{BK}_csv_sha256"],
                    [R.load_recipe(ROOT, manifest, BK)["reference"]]))
for name, path, sha, extra in COMPARE:
    REF = None if SMOKE else R.find_reference(ROOT, name, sha, extra=extra)
    if REF:
        cmp = dict(R.compare_csv(path, REF), reference=REF, reference_csv_sha256=sha, submission_sha256=R.sha256(path))
        print(name, json.dumps(cmp, indent=1))
        json.dump(cmp, open(os.path.join(OUT, f"compare_{name}.json"), "w"), indent=1)
    else:
        print(f"{name}.csv not available (or smoke run): comparison skipped")
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nbf.validate(nb)
nbf.write(nb, DST)
print("wrote", DST, len(cells), "cells")
