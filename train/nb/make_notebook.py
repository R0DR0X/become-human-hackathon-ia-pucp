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
# Notebook de reproducibilidad · submission C10 (LB público 0.49673)

Este notebook reproduce nuestra mejor submission, **C10**. Parte de **C1** (LB público 0.49650): el promedio con
pesos iguales de **20 U-Nets residuales** entrenadas con toda la data de entrenamiento, más una **corrección lineal
por píxel del viento (U, V) a las 00 UTC** mezclada 50/50 con el ensamble. C10 añade un último paso: cada campo
predicho se **proyecta sobre las 75 componentes principales** de los campos WRF de entrenamiento (por variable,
centrado por píxel), lo que elimina ruido espacial que no se parece a ningún patrón real del WRF.

Tiene dos modos, que se eligen con la variable `MODE` de la celda siguiente, y la variable `TARGET` elige la
submission (`"C10"` por defecto, `"C1"` sin la proyección PCA):

| Modo | Qué hace | Tiempo aproximado |
|---|---|---|
| `"predict"` (por defecto) | Carga los pesos fp16 de `models/` (o del dataset privado de Kaggle `rodrigopiantoanton/bh-weights` si se adjunta como input), predice el periodo de test y escribe `submission.csv`. | ~35 min en CPU, pocos minutos en GPU |
| `"train"` | Reentrena los 20 miembros desde la data oficial, con sus semillas fijas, y luego predice. | ~70 min en Kaggle con 2× T4 |

Reglas que cumple: solo usa la data oficial de la competencia (`train.npz`, `test.npz`, `static.npz`), semillas fijas,
rutas relativas y pesos en `models/`. El código de entrenamiento y de predicción es el mismo que usamos en los
experimentos (`train/exp/unet.py`, `train/common.py`, `train/exp/t8_eval.py`); este notebook solo lo orquesta.
""")

code("""
# Configuration
MODE = "predict"   # "predict": fp16 weights from models/  |  "train": retrain the 20 members, then predict
TARGET = "C10"     # "C10": C1 + PCA projection (k=75)  |  "C1": without the projection
SMOKE = False      # True: quick code-path check (1 member; in train mode only 1 epoch)

import os
MODE = os.environ.get("BH_MODE", MODE)                     # optional overrides for automated runs
TARGET = os.environ.get("BH_TARGET", TARGET)
SMOKE = os.environ.get("BH_SMOKE", str(SMOKE)).lower() in ("1", "true", "yes")
assert MODE in ("predict", "train"), MODE
assert TARGET in ("C10", "C1"), TARGET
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
`rodrigopiantoanton/bh-weights` (*Add Input → Your Datasets*).
""")

code("""
import sys, glob, json, time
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
R.setup_paths(ROOT)                  # train/, train/exp/, train/nb/ on sys.path
os.chdir(ROOT)                       # from here on, repository paths are relative

import torch
from common import load, write_submission, VARS

KAGGLE = R.on_kaggle()
MODELS = R.find_models(ROOT, weights=(MODE == "predict"))   # train mode only needs manifest.json
OUT = os.environ.get("BH_OUT") or ("/kaggle/working" if KAGGLE else os.path.join("train", "nb", "out"))
os.makedirs(OUT, exist_ok=True)
print("environment:", "Kaggle" if KAGGLE else "local", "| root:", ROOT, "| models:", MODELS, "| outputs:", OUT)
print("torch", torch.__version__, "| GPUs:", torch.cuda.device_count())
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
## 3. Miembros del ensamble

`models/manifest.json` lista los 20 miembros con los argumentos exactos con los que se entrenaron, su semilla y el
sha256 de cada archivo de pesos. Todos usan `split=full` (toda la data de entrenamiento), la base
GFS interpolado + sesgo medio por hora y celda, y lags de GFS de −2 a +2 horas. Se diferencian en ancho, tasa de
aprendizaje, semilla y algunas variantes de entrada (`thermo`, `hdiff`, `doury`, `nolearned`, `scoredw`, `metricloss`),
que aportan diversidad al ensamble.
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
print(len(members), "members | 00 UTC wind fix alpha =", manifest["windfix_alpha"])
table
""")

md("""
## 4a. Modo `train`: reentrenar los miembros

Cada miembro se entrena con `train/exp/unet.py` y sus argumentos guardados (incluida la semilla), en una cola por
GPU en paralelo. Cada entrenamiento guarda los pesos EMA y la predicción del test. Luego los pesos se exportan
a fp16 en `OUT/models/`, sin tocar los pesos congelados de `models/`.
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
    json.dump(dict(manifest, members=new, smoke=SMOKE), open(os.path.join(NEW_MODELS, "manifest.json"), "w"), indent=1)
""")

md("""
## 4b. Modo `predict`: cargar los pesos fp16 de `models/`

Para cada miembro se verifica el sha256 del archivo, se ejecuta la misma preparación de entradas de
`train/exp/unet.py` (interpolación bilineal del GFS a 3 km, base con sesgo medio, normalización, canales estáticos
del DEM), se comprueba que la normalización recalculada coincide con `models/norm_stats.npz`, se cargan los pesos
y se usa la función `predict` de `unet.py`. La corrección de viento de las 00 UTC usa los coeficientes guardados en
`models/windfix00.npy`, verificados contra el ajuste recalculado con `t8_eval.wind_map`.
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
    windfix = R.fit_windfix(d)
    W = np.load(os.path.join(MODELS, "windfix00.npy"))
    assert np.allclose(R.windfix_weights(windfix), W, rtol=1e-6, atol=1e-8), "00 UTC fix differs from models/"
    R.use_windfix_weights(windfix, W)
    if TARGET == "C10":
        pca_mu, pca_V = R.load_pca(os.path.join(MODELS, manifest["pca"]["file"]))
""")

md("""
## 5. Ensamble y corrección de viento a las 00 UTC

El ensamble es el promedio simple de los miembros, sin pesos ajustados al leaderboard. El WRF se reinicia cada día a
las 00 UTC, y a esa hora un mapa lineal por píxel del viento GFS interpolado predice mejor U y V que la red. Por eso,
solo a las 00 UTC, U y V = 0.5 · ensamble + 0.5 · mapa lineal. Al final la humedad relativa se recorta a [0, 100].
""")

code("""
P = P_sum / len(members)
P = R.finish(P, d, windfix, manifest["windfix_alpha"])
print("C1 test means", dict(zip(VARS, P.mean((0, 1, 2)).round(3).tolist())))
""")

md("""
## 5b. Proyección PCA (solo `TARGET = "C10"`)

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
else:
    print("TARGET = C1: no PCA projection")
""")

md("""
## 6. `submission.csv`

Se escribe con el mismo formato que `sample_submission.csv` (ids `AAAAMMDDHH_fila_columna`, solo horas evaluadas)
y se verifican columnas, número de filas, ids y ausencia de NaN.
""")

code("""
SUB = os.path.join(OUT, "submission.csv")
write_submission(P, d["tte"], SUB)
checks = R.check_submission(SUB)
print(SUB, checks, R.sha256(SUB))
assert all(checks.values())
""")

md("""
## 7. Comparación con la submission original (opcional)

Solo si existe el CSV original (`train/exp/out/cands/C10.csv` o `C1.csv`, en el repositorio de desarrollo). Los
pesos en fp16 producen diferencias muy pequeñas respecto al CSV original, que se generó con los pesos en fp32.
""")

code("""
REF = os.path.join("train", "exp", "out", "cands", f"{TARGET}.csv")
if os.path.exists(REF) and not SMOKE:
    cmp = R.compare_csv(SUB, REF)
    print(json.dumps(cmp, indent=1))
else:
    print(f"{TARGET}.csv not available (or smoke run): comparison skipped")
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nbf.validate(nb)
nbf.write(nb, DST)
print("wrote", DST, len(cells), "cells")
