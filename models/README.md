# models/

Pesos del modelo final y lo que necesita `train/submission_notebook.ipynb` en modo `predict` para reproducir la
submission **C15a** (LB público 0.51077, por defecto) o, con `TARGET = "C10"` / `"C1"`, las submissions anteriores
**C10** (LB público 0.49673) y **C1** (LB público 0.49650).

| Archivo | Contenido | En git |
|---|---|---|
| `manifest.json` | Los 20 miembros, sus argumentos de entrenamiento, semillas, el sha256 de cada archivo, la receta PCA (`pca`) y la receta de C15a (`c15a`) | sí |
| `windfix00.npy` | Coeficientes (2450 píxeles × 3 × 2) de la corrección lineal del viento U, V a las 00 UTC (C1, C10) | sí |
| `<miembro>.pt` | Pesos EMA de cada U-Net en fp16 (`state_dict` de PyTorch, sin optimizador), ~280 MB en total | no |
| `norm_stats.npz` | Estadísticas de normalización (sesgo por hora y celda, medias y desvíos) para verificar la data | no |
| `pca_k75.npz` | Proyección PCA de C10: centro por píxel `mu` (70×35×4) y las 75 primeras componentes `V` (4×2450×75) de los campos WRF de entrenamiento | no |
| `h00_full.npz` | Modelo de las 00 UTC de C15a: por variable, medias `mu`, desvíos `sd`, media del objetivo `ym` y coeficientes `W` (70×35×13) de la ridge por píxel, 3 MB | no |
| `fbn3_full_coef.npz` | Coeficientes de FBn3_full para el producto (`app/engine`): `W` (2450 píxeles × 134 variables × 4) y `b` (2450 × 4) en float32, ya con la estandarización incluida (residuo = f · W + b sobre el GFS interpolado), 5 MB. Reajuste determinista de `fam_b.py --split full` con la data oficial: reproduce `FBn3_full_test.npy` en el 99.7 % de los valores (float16) | no |
| `gltau30_full_coef.npz` | Coeficientes de GLtau30 (miembro del zoo8 de C15a, `train/exp/t29/zoo.py`: un solo ajuste para todas las horas, pendientes globales + armónicos de la hora, peso de los últimos 30 días), la ridge **por defecto** del producto (`app/engine`): `W` (2450 píxeles × 186 variables × 4) float32, `b` (2450 × 4) y `mu`, `sd` (40 grupos × 186), 7 MB. Reajuste determinista con la data oficial (idéntico bit a bit al repetirlo); reproduce `train/exp/out/t29/m_GLtau30_<fold>.npy` en el 99.99 % de los valores (float16) | no |

Se generan con `.venv/bin/python train/nb/build_models.py`, `.venv/bin/python train/nb/build_pca.py`,
`.venv/bin/python train/nb/build_c15a.py` y (para el producto) `.venv/bin/python -m app.engine construir-gltau30` y `construir-fbn3`. Los `.pt` y `.npz` no se suben a GitHub (`.gitignore`).

## Cómo se arma C15a

1. **ens20**: promedio simple de las 20 U-Nets de esta carpeta (sin recortar).
2. **zoo8**: promedio simple de 8 ridges que corrigen el GFS interpolado: **FBn3** (ridge multivariable por píxel,
   `train/exp/fam2/fam_b.py`) y **7 ridges por hora** (`train/exp/t29/zoo.py`): los píxeles que comparten la celda GFS
   más cercana comparten un modelo, ajustado por separado para cada hora evaluada con más peso en las horas
   cercanas. Variantes: vecindad 3×3 o 5×5, lags de −2 a +2 h, lags hasta ±6 h, solo lag 0, peso de los últimos
   30 días, y una ridge única para todas las horas.
3. **Mezcla**: 0.60 · ens20 + 0.40 · zoo8 en cada hora evaluada.
4. **Modelo de las 00 UTC** (`h00_full.npz`, `train/exp/t25/h00.py`): ridge por píxel ajustada solo con los frames de
   las 00 UTC (el WRF arranca de cero a esa hora). A las 00 UTC, `final = α · modelo00 + (1 − α) · mezcla`, con
   α = 0.5615 (RH), 0.974 (T), 0.9719 (U), 0.9602 (V).
5. La humedad relativa se recorta a [0, 100].

Las ridges no se guardan: sus coeficientes ocuparían ~424 MB y el ajuste no tiene azar, así que el notebook las
reajusta con la data oficial (FBn3 ~2 min y las 7 ridges por hora ~3 min con 4 núcleos de CPU, ~2.2 GB de RAM;
el modo `predict` completo tardó 28 min en una CPU de 4 núcleos). El modelo de las
00 UTC sí se guarda porque es pequeño; el notebook lo reajusta igual y muestra que la diferencia es 0.

## Dataset de Kaggle (privado)

Los 25 archivos están publicados en el dataset **privado** de Kaggle
[`rodrigopiantoanton/bh-weights`](https://www.kaggle.com/datasets/rodrigopiantoanton/bh-weights)
(`isPrivate: true`; solo lo ve la cuenta dueña y quien ella invite como colaborador). La versión 2 añadió
`h00_full.npz` y la receta `c15a` del manifest.

Cómo lo usa el notebook: en Kaggle se adjunta el dataset (*Add Input → Your Datasets → bh-weights*) junto con la
competencia. En modo `predict`, el notebook busca los pesos en `$BH_MODELS`, luego en `models/` y luego en cualquier
carpeta de `/kaggle/input` que tenga `manifest.json` y los 20 `.pt`; verifica el sha256 de cada archivo antes de
usarlo.

## C15a, C10 o C1

En la primera celda del notebook, `TARGET = "C15a"` (por defecto) arma la receta de arriba; `TARGET = "C10"` usa
solo las U-Nets con la corrección de viento de las 00 UTC (`windfix00.npy`) y la proyección PCA (`pca_k75.npz`);
`TARGET = "C1"` omite la proyección. También se puede elegir con la variable de entorno `BH_TARGET`.
