# models/

Pesos del modelo final y lo que necesita `train/submission_notebook.ipynb` en modo `predict` para reproducir la
submission **C17b** (LB público 0.51159, por defecto) o, con `TARGET = "C15a"` / `"C10"` / `"C1"`, las submissions
**C15a** (LB público 0.51077), **C10** (0.49673) y **C1** (0.49650).

| Archivo | Contenido | En git |
|---|---|---|
| `manifest.json` | Los 20 miembros, sus argumentos de entrenamiento, semillas, el sha256 de cada archivo, la receta PCA (`pca`) y las recetas de C15a (`c15a`) y C17b (`c17b`) | sí |
| `windfix00.npy` | Coeficientes (2450 píxeles × 3 × 2) de la corrección lineal del viento U, V a las 00 UTC (C1, C10) | sí |
| `<miembro>.pt` | Pesos EMA de cada U-Net en fp16 (`state_dict` de PyTorch, sin optimizador), ~280 MB en total | no |
| `norm_stats.npz` | Estadísticas de normalización (sesgo por hora y celda, medias y desvíos) para verificar la data | no |
| `pca_k75.npz` | Proyección PCA de C10: centro por píxel `mu` (70×35×4) y las 75 primeras componentes `V` (4×2450×75) de los campos WRF de entrenamiento | no |
| `h00_full.npz` | Modelo de las 00 UTC de C15a y C17b: por variable, medias `mu`, desvíos `sd`, media del objetivo `ym` y coeficientes `W` (70×35×13) de la ridge por píxel, 3 MB | no |
| `LGBr_full_{RH,T,U,V}.txt` | Los 4 modelos LightGBM de LGBr (C17b), uno por variable, en el formato de texto de LightGBM 4.6 (~80 MB en total). Los entrenó el notebook privado de Kaggle `rodrigopiantoanton/bh-t22b-full` (`train/exp/t22b/kaggle_t22b.sh full`); aquí son enlaces duros a la copia descargada en `train/exp/out/t22b/` | no (`models/.gitignore`) |
| `fbn3_full_coef.npz` | Coeficientes de FBn3_full para el producto (`app/engine`): `W` (2450 píxeles × 134 variables × 4) y `b` (2450 × 4) en float32, ya con la estandarización incluida (residuo = f · W + b sobre el GFS interpolado), 5 MB. Reajuste determinista de `fam_b.py --split full` con la data oficial: reproduce `FBn3_full_test.npy` en el 99.7 % de los valores (float16) | no |
| `gltau30_full_coef.npz` | Coeficientes de GLtau30 (miembro del zoo, `train/exp/t29/zoo.py`: un solo ajuste para todas las horas, pendientes globales + armónicos de la hora, peso de los últimos 30 días), la ridge **por defecto** del producto (`app/engine`): `W` (2450 píxeles × 186 variables × 4) float32, `b` (2450 × 4) y `mu`, `sd` (40 grupos × 186), 7 MB. Reajuste determinista con la data oficial (idéntico bit a bit al repetirlo); reproduce `train/exp/out/t29/m_GLtau30_<fold>.npy` en el 99.99 % de los valores (float16) | no |

Se generan con `.venv/bin/python train/nb/build_models.py`, `.venv/bin/python train/nb/build_pca.py`,
`.venv/bin/python train/nb/build_c15a.py`, `.venv/bin/python train/nb/build_c17b.py` y (para el producto)
`.venv/bin/python -m app.engine construir-gltau30` y `construir-fbn3`. Los `.pt`, `.npz` y `LGBr_full_*.txt` no se
suben a GitHub (`.gitignore`, `models/.gitignore`).

## Cómo se arma C17b

1. **ens20**: promedio simple de las 20 U-Nets de esta carpeta (sin recortar).
2. **zoo5**: promedio simple de 5 ridges "por hora" (`train/exp/t29/zoo.py`, `zoo5` de `train/exp/t41/zoo5_full.py`):
   los píxeles que comparten la celda GFS más cercana comparten un modelo, ajustado por separado para cada hora
   evaluada con más peso en las horas cercanas. Los 5 miembros: HLc5 (vecindad 5×5), HLd_tau30 (peso de los últimos
   30 días), HLg_lag6 (lags hasta ±6 h), GLtau30 (una ridge única para todas las horas) y HLf_lag0 (solo lag 0). La RH
   se recorta a [0, 100].
3. **LGBr** (`train/exp/t22b/t22b_lgb.py`): FBn3 (ridge multivariable por píxel, `train/exp/fam2/fam_b.py`) más un
   modelo LightGBM por variable que predice el residuo WRF − FBn3 con 140 entradas (GFS interpolado y las 3×3 celdas
   GFS vecinas en los lags −1, 0, +1, la hora, el terreno, el viento, la corrección de FBn3 y el sesgo medio por hora y
   píxel). La RH se recorta a [0, 100].
4. **Mezcla con pesos por variable** en cada hora evaluada:

   | Variable | ens20 | zoo5 | LGBr |
   |---|---|---|---|
   | RH | 0.55 | 0.45 | 0 |
   | T | 0.40 | 0.45 | 0.15 |
   | U | 0.55 | 0.30 | 0.15 |
   | V | 0.55 | 0.35 | 0.10 |

5. **Modelo de las 00 UTC** (`h00_full.npz`, `train/exp/t25/h00.py`): ridge por píxel ajustada solo con los frames de
   las 00 UTC (el WRF arranca de cero a esa hora). A las 00 UTC, `final = α · modelo00 + (1 − α) · mezcla`, con
   α = 0.5615 (RH), 0.974 (T), 0.9719 (U), 0.9602 (V), los mismos de C15a.
6. La humedad relativa se recorta a [0, 100].

El manifest (`c17b.coef`) guarda los coeficientes exactos que usó `train/exp/t41/t41_build.py`: 8 horas × 4 variables ×
[ens20, zoo5, LGBr, modelo00].

Las ridges (FBn3 y las de zoo5) no se guardan: no tienen azar, así que el notebook las reajusta con la data oficial
(FBn3 ~2 min y zoo5 ~2 min con 4 núcleos de CPU, ~2.2 GB de RAM). Los modelos LightGBM sí se guardan, porque
entrenarlos toma ~90 min con 4 CPU (modo `train`: `train/exp/t23/ridge_oof.py` + `t22b_lgb.py`, semilla 0). Para
predecir el test, LGBr solo necesita el FBn3 de las horas de test, que es exactamente la predicción de FBn3 que el
notebook reajusta (igual bit a bit a la del archivo de T23 con que se entrenó LightGBM). El modelo de las 00 UTC sí se
guarda porque es pequeño; el notebook lo reajusta igual y muestra que la diferencia es 0.

## Cómo se arma C15a

1. **ens20**, como arriba.
2. **zoo8**: promedio simple de FBn3 y 7 ridges por hora (los 5 de zoo5 más HLa y HLb: vecindad 3×3 con σ de 1 y 2 h).
3. **Mezcla**: 0.60 · ens20 + 0.40 · zoo8 en cada hora evaluada.
4. El mismo modelo de las 00 UTC y el recorte de la RH.

## En Kaggle (todo privado)

Los archivos de esta carpeta, salvo los modelos LightGBM, están en el dataset **privado** de Kaggle
[`rodrigopiantoanton/bh-weights`](https://www.kaggle.com/datasets/rodrigopiantoanton/bh-weights)
(`isPrivate: true`; solo lo ve la cuenta dueña y quien ella invite como colaborador). La versión 2 añadió
`h00_full.npz` y la receta `c15a` del manifest. Los 4 modelos LightGBM de C17b no se volvieron a subir: están en la
salida del notebook **privado** [`rodrigopiantoanton/bh-t22b-full`](https://www.kaggle.com/code/rodrigopiantoanton/bh-t22b-full),
el mismo que los entrenó, y se adjuntan como input (*Add Input → Your Work → bh-t22b-full*). El notebook verifica el
sha256 de cada archivo antes de usarlo. La receta `c17b` viaja en `models/manifest.json` del repositorio: si el
manifest del dataset no la tiene, el notebook la toma de ahí (con la misma lista de miembros).

Cómo lo usa el notebook: en Kaggle se adjuntan el dataset y, para C17b, la salida de `bh-t22b-full`, junto con la
competencia. En modo `predict`, el notebook busca los pesos en `$BH_MODELS`, luego en `models/` y luego en cualquier
carpeta de `/kaggle/input` que tenga `manifest.json` y los 20 `.pt`; los modelos LightGBM, en esa misma carpeta, en
`models/`, en `$BH_LGBR` y en cualquier carpeta de `/kaggle/input` que los contenga.
`train/nb/kaggle_push.py --mode predict --cpu --target C17b` adjunta los dos inputs solo.

## C17b, C15a, C10 o C1

En la primera celda del notebook, `TARGET = "C17b"` (por defecto) arma la receta de arriba; `TARGET = "C15a"` la de
C15a; `TARGET = "C10"` usa solo las U-Nets con la corrección de viento de las 00 UTC (`windfix00.npy`) y la proyección
PCA (`pca_k75.npz`); `TARGET = "C1"` omite la proyección. También se puede elegir con la variable de entorno
`BH_TARGET`.
