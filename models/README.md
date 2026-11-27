# models/

Pesos del modelo final: los mismos que generaron la submission **C1** (LB público 0.49650) y que carga
`train/submission_notebook.ipynb` en modo `predict`.

| Archivo | Contenido | En git |
|---|---|---|
| `manifest.json` | Lista de los 20 miembros, sus argumentos de entrenamiento, semillas y el sha256 de cada archivo | sí |
| `windfix00.npy` | Coeficientes (2450 píxeles × 3 × 2) de la corrección lineal del viento U, V a las 00 UTC | sí |
| `<miembro>.pt` | Pesos EMA de cada U-Net en fp16 (`state_dict` de PyTorch, sin optimizador), ~280 MB en total | no |
| `norm_stats.npz` | Estadísticas de normalización (sesgo por hora y celda, medias y desvíos) para verificar la data | no |

Se generan con `.venv/bin/python train/nb/build_models.py` a partir de los entrenamientos originales.
Los `.pt` y `.npz` no se suben a GitHub (`.gitignore`); se publicarán aparte (Hugging Face o dataset de Kaggle).

Link a los pesos (solo si no están en esta carpeta): [pegar link]
