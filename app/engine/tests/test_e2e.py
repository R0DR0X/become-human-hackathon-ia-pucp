"""De punta a punta sin red: caché del GFS en vivo con una descarga simulada, y una corrida offline sobre un tramo del
GFS de test de la competencia (data/test.npz) con 2 U-Nets. Se salta si faltan data/ o models/ (git-ignored)."""
import json, os, tempfile, time, unittest

import numpy as np

from app.engine import config as K
from app.engine import gfs
from app.engine import outputs as O

DESDE = "2024070500"


def need_files():
    req = [K.ROOT / "data" / "test.npz", K.STATIC, K.GLTAU30_COEF, K.H00_FILE, K.NORM_STATS, K.MODELS / "F64_s0.pt",
           K.MODELS / "F64_s1.pt"]
    miss = [str(p) for p in req if not os.path.exists(p)]
    if miss:
        raise unittest.SkipTest(f"faltan archivos: {miss}")


def test_cache_gfs_respeta_3_horas():
    calls = []

    def fake_fetch(forecast_hours, past_hours, cache_path):
        calls.append((forecast_hours, past_hours, cache_path))
        t = np.array([f"202612{d:02d}{h:02d}" for d in (1, 2, 3, 4) for h in range(24)])
        return np.zeros((len(t), 17, 13, 4), np.float32), t

    with tempfile.TemporaryDirectory() as d:
        X, t, info = gfs.gfs_en_vivo(72, cache_dir=d, log=lambda *_: None, _fetch=fake_fetch)
        assert not info["cache"] and len(calls) == 1
        assert calls[0] == (72 + K.LAG_MAX + 3, K.LAG_MAX, None)
        X2, t2, info2 = gfs.gfs_en_vivo(72, cache_dir=d, log=lambda *_: None, _fetch=fake_fetch)
        assert info2["cache"] and len(calls) == 1 and (t2 == t).all()           # < 3 h: no new download
        meta = os.path.join(d, "gfs_cache.json")
        m = json.load(open(meta)); m["descargado_epoch"] = time.time() - 3.01 * 3600
        json.dump(m, open(meta, "w"))
        _, _, info3 = gfs.gfs_en_vivo(72, cache_dir=d, log=lambda *_: None, _fetch=fake_fetch)
        assert not info3["cache"] and len(calls) == 2                            # older than 3 h: refresh


def test_horas_faltantes_se_rechazan():
    try:
        gfs._check_consecutive(["2026120100", "2026120101", "2026120103"])
    except AssertionError:
        return
    raise AssertionError("hueco no detectado")


def test_offline_de_punta_a_punta():
    need_files()
    from app.engine import pipeline
    X, t, fuente = gfs.gfs_de_archivo(K.ROOT / "data" / "test.npz", DESDE, 72)
    assert t[0] == "2024070420" and len(t) == 72 + 2 * K.LAG_MAX
    i0, i1 = gfs.ventana(t, DESDE, 72)
    with tempfile.TemporaryDirectory() as d:
        res = pipeline.correr(X, t, i0, i1, fuente, d, "2", 2, con_campos=True, log=lambda *_: None)
        doc = O.read_json(os.path.join(d, "pronostico.json"))
        bol = json.load(open(os.path.join(d, "boletines.json"), encoding="utf-8"))
        txt = {f: open(os.path.join(d, "boletines", f), encoding="utf-8").read() for f in os.listdir(os.path.join(d, "boletines"))}
    assert res["horas"] == 72 and res["desde_utc"] == DESDE and res["hasta_utc"] == "2024070723"
    assert doc["horas_utc"][0] == DESDE and len(doc["horas_utc"]) == 72
    assert doc["modelo"]["miembros_unet"] == ["F64_s0", "F64_s1"]
    assert doc["modelo"]["ridge"] == "GLtau30" and doc["modelo"]["pesos"] == {"unet": 0.60, "gltau30": 0.40}
    assert len(doc["lugares"]) == len(K.LUGARES) and set(txt) == {f"{p[0]}.txt" for p in K.LUGARES} | {"autoridades.txt"}
    for k, s in bol["textos"].items():
        assert 100 < len(s) < 4096, (k, len(s))                                  # bounded plain-text bulletin
        assert s.startswith("Nina Alerta · ") and "No pronostica lluvia" in s
    # the levels in the JSON are those of the decoded fields (thresholds applied to the model output)
    from app.engine import hazards as Hz
    T = O.decode_array(doc["campos"]["T_C"])
    hel = O.decode_array(doc["peligros"]["helada"]["niveles_grilla"])
    clear = (np.abs(T - 2.0) > 0.06) & (np.abs(T) > 0.06) & (np.abs(T + 3.0) > 0.06)   # away from field rounding
    lvT = Hz.nivel({"T_C": T.astype(np.float32)}, K.PELIGROS["helada"]["niveles"])
    assert clear.mean() > 0.9 and (lvT[clear] == hel[clear]).all()
    hz = doc["lugares"][0]
    assert hz["id"] == "huaraz" and len(hz["horario"]["T_C"]) == 72 and 1 <= len(hz["dias"]) <= 4
    # physically plausible July (dry season) fields in the Callejón de Huaylas
    assert -25 < T.min() < T.max() < 35


def test_modelo_reproduce_la_prediccion_de_test_guardada():
    """The engine's U-Net path equals the training run's own test prediction (float16 file) up to fp16 rounding."""
    need_files()
    ref = K.ROOT / "train" / "exp" / "out" / "F64_s0_test.npy"
    if not ref.exists():
        raise unittest.SkipTest(f"falta {ref}")
    from app.engine import model as M
    te = np.load(K.ROOT / "data" / "test.npz")
    X, t = te["X"][:48].astype(np.float32), te["times"][:48].astype(str)
    P, _ = M.predict_unets(X, t, M.Grid(), M.select_members("F64_s0"), log=lambda *_: None)
    R = np.load(ref)[:48].astype(np.float32)
    # the last 2 hours of a 48 h slice lack their +1/+2 h lags (the full test period has them), so compare hours
    # 0..45 only; this is why the engine always fetches LAG_MAX extra hours on both sides of its 72 h window
    P, R = P[:46], R[:46]
    tol = np.array([0.07, 0.15, 0.03, 0.03])                                     # fp16 step + CPU vs GPU noise
    assert (np.abs(P - R).max((0, 1, 2)) <= tol).all(), np.abs(P - R).max((0, 1, 2))
