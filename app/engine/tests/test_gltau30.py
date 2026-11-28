"""GLtau30 como ridge del producto: coeficientes guardados (models/gltau30_full_coef.npz) que reproducen el miembro
GLtau30 del zoo de C15a (train/exp/t29/zoo.py) y se extienden a las 24 horas; FBn3 sigue elegible; título Nina Alerta.
Los tests con data/ o models/ (git-ignored) se saltan si faltan."""
import json, os, sys, unittest

import numpy as np

from app.engine import boletin as B
from app.engine import config as K
from app.engine import hazards as Hz
from app.engine import places as Pl
from app.engine.tests.test_outputs import FakeGrid

HERE = os.path.dirname(os.path.abspath(__file__))


def need(*paths):
    miss = [str(p) for p in paths if not os.path.exists(p)]
    if miss:
        raise unittest.SkipTest(f"faltan archivos: {miss}")


def test_ridge_del_producto_es_gltau30_y_fbn3_sigue_elegible():
    from app.engine import model as M
    assert K.RIDGE == "GLtau30" and K.RIDGES == ("GLtau30", "FBn3")
    assert (K.PESO_UNET, K.PESO_RIDGE) == (0.60, 0.40)
    assert K.GLTAU30_COEF.name == "gltau30_full_coef.npz"
    try:
        M.predict_ridge("FBn5", None, None, None)
    except ValueError as e:
        assert "FBn5" in str(e)
    else:
        raise AssertionError("ridge desconocida aceptada")


def test_gltau30_guardado_reproduce_el_miembro_del_zoo_y_cubre_24_horas():
    """Stored full-data coefficients vs a fresh zoo.member refit (the C15a code) on the first 72 test hours."""
    need(K.GLTAU30_COEF, K.ROOT / "data" / "train.npz", K.ROOT / "data" / "test.npz", K.STATIC)
    from app.engine import model as M
    sys.path.insert(0, str(K.ROOT / "train" / "exp" / "t29"))
    import zoo
    ctx = zoo.Context()
    tri, pri = ctx.rows("full")
    pri = pri[:72]
    R = zoo.member(ctx, tri, pri, **zoo.ZOO["GLtau30"])                    # NaN at unscored hours
    te = np.load(K.ROOT / "data" / "test.npz")
    X, t = te["X"].astype(np.float32), te["times"].astype(str)
    P = M.predict_gltau30(X, t, M.Grid(), rows=np.arange(72))
    sc = np.isin(ctx.hh[pri], zoo.SCORED)
    assert sc.sum() == 24 and np.isnan(R[~sc]).all()
    d = np.abs(P[sc].astype(np.float64) - R[sc])
    assert d.max() < 1e-3, d.max((0, 1, 2))
    eq16 = (P[sc].astype(np.float16) == R[sc].astype(np.float16)).mean()
    assert eq16 > 0.999, eq16
    # every hour is predicted (the global fit has hour harmonics), physically plausible
    assert np.isfinite(P).all() and P[..., 0].min() >= 0 and P[..., 0].max() <= 100
    assert 230 < P[..., 1].min() < P[..., 1].max() < 315


def test_gltau30_constantes_iguales_al_zoo():
    from app.engine import model as M
    sys.path.insert(0, str(K.ROOT / "train" / "exp" / "t29"))
    try:
        import zoo
    except Exception as e:                                                  # pragma: no cover
        raise unittest.SkipTest(f"train/exp/t29/zoo.py no importable: {e}")
    c = zoo.ZOO["GLtau30"]
    assert "sig" not in c and c["lam"] == M.GL_LAM and c["tau"] == M.GL_TAU
    import inspect
    sig = inspect.signature(zoo.member).parameters
    assert tuple(sig["lags"].default) == M.GL_LAGS and sig["ns"].default == M.GL_NS


def test_titulo_nina_alerta_en_los_boletines():
    assert K.TITULO == "Nina Alerta"
    rng = np.random.default_rng(5)
    H = 30
    t = np.array([f"202612{1 + h // 24:02d}{h % 24:02d}" for h in range(H)])
    P = np.stack([rng.uniform(10, 90, (H, 70, 35)), rng.uniform(265, 290, (H, 70, 35)),
                  rng.normal(0, 6, (H, 70, 35)), rng.normal(0, 6, (H, 70, 35))], -1).astype(np.float32)
    f = Hz.campos(P)
    lv = Hz.niveles(f)
    lug = Pl.productos_lugares(f, lv, t, Pl.tabla_lugares(FakeGrid()))
    em = Hz.hora_local(t[0])
    assert B.boletin_lugar(lug[0], em).startswith("Nina Alerta · ")
    assert B.boletin_autoridades(lug, B.resumen_grilla(lv, t), em).startswith("Nina Alerta · Boletín para autoridades")


def test_readme_muestra_la_brecha_medida():
    """The README table carries the numbers of brecha_c15a.json (the measured product gap, GLtau30 product)."""
    b = json.load(open(os.path.join(HERE, "..", "brecha_c15a.json"), encoding="utf-8"))
    r = b["resumen"]
    assert r["ridge"] == "GLtau30"
    readme = open(os.path.join(HERE, "..", "README.md"), encoding="utf-8").read()
    for k in ("producto_V1", "producto_VM", "C15a_analogo_V1", "C15a_analogo_VM"):
        assert f"{r[k]:.5f}" in readme, (k, r[k])
    for k in ("brecha_V1", "brecha_VM"):
        assert f"{r[k]:+.4f}".replace("-", "−") in readme, (k, r[k])
