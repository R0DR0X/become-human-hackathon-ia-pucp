# models/

Pesos del modelo final y lo que necesita `train/submission_notebook.ipynb` en modo `predict` para reproducir la
submission **C10** (LB público 0.49673) o, con `TARGET = "C1"`, la submission **C1** (LB público 0.49650).

| Archivo | Contenido | En git |
|---|---|---|
| `manifest.json` | Los 20 miembros, sus argumentos de entrenamiento, semillas, el sha256 de cada archivo y la receta PCA (`pca`) | sí |
| `windfix00.npy` | Coeficientes (2450 píxeles × 3 × 2) de la corrección lineal del viento U, V a las 00 UTC | sí |
| `<miembro>.pt` | Pesos EMA de cada U-Net en fp16 (`state_dict` de PyTorch, sin optimizador), ~280 MB en total | no |
| `norm_stats.npz` | Estadísticas de normalización (sesgo por hora y celda, medias y desvíos) para verificar la data | no |
| `pca_k75.npz` | Proyección PCA de C10: centro por píxel `mu` (70×35×4) y las 75 primeras componentes `V` (4×2450×75) de los campos WRF de entrenamiento | no |

Se generan con `.venv/bin/python train/nb/build_models.py` y `.venv/bin/python train/nb/build_pca.py`.
Los `.pt` y `.npz` no se suben a GitHub (`.gitignore`).

## Dataset de Kaggle (privado)

Los 24 archivos están publicados en el dataset **privado** de Kaggle
[`rodrigopiantoanton/bh-weights`](https://www.kaggle.com/datasets/rodrigopiantoanton/bh-weights)
(`isPrivate: true`; solo lo ve la cuenta dueña y quien ella invite como colaborador).

Cómo lo usa el notebook: en Kaggle se adjunta el dataset (*Add Input → Your Datasets → bh-weights*) junto con la
competencia. En modo `predict`, el notebook busca los pesos en `$BH_MODELS`, luego en `models/` y luego en cualquier
carpeta de `/kaggle/input` que tenga `manifest.json` y los 20 `.pt`; verifica el sha256 de cada archivo antes de
usarlo.

## C10 o C1

En la primera celda del notebook, `TARGET = "C10"` (por defecto) aplica al final la proyección PCA con
`pca_k75.npz`; `TARGET = "C1"` la omite. También se puede elegir con la variable de entorno `BH_TARGET`.
