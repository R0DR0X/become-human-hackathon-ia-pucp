"""JSON web: codificación de arreglos, ida y vuelta por disco, validación del esquema y la mezcla del producto."""
import copy, json, os, sys, tempfile, unittest

import numpy as np

from app.engine import config as K
from app.engine import hazards as Hz
from app.engine import outputs as O
from app.engine import places as Pl


class FakeGrid:
    def __init__(self):
        self.wlat = np.linspace(-10.2642, -8.4031, 70).astype(np.float32)
        self.wlon = np.linspace(-78.033, -77.1036, 35).astype(np.float32)
        self.dem = np.linspace(500, 5500, 70 * 35, dtype=np.float32).reshape(70, 35)

    def nearest(self, lat, lon):
        return int(np.abs(self.wlat - lat).argmin()), int(np.abs(self.wlon - lon).argmin())


def fake_doc(H=6, con_campos=True):
    rng = np.random.default_rng(0)
    t = np.array([f"20261201{h:02d}" for h in range(H)])
    P = np.stack([rng.uniform(10, 90, (H, 70, 35)), rng.uniform(265, 290, (H, 70, 35)),
                  rng.normal(0, 6, (H, 70, 35)), rng.normal(0, 6, (H, 70, 35))], -1).astype(np.float32)
    f = Hz.campos(P)
    lv = Hz.niveles(f)
    g = FakeGrid()
    lug = Pl.productos_lugares(f, lv, t, Pl.tabla_lugares(g))
    doc = O.build_json(t, lv, f, g, lug, {"miembros_unet": ["x"]}, {"proveedor": "test"}, con_campos=con_campos,
                       generado="2026-12-01T00:00:00Z")
    return doc, lv, f


def test_encode_decode_uint8_y_int16_escalado():
    a = np.random.default_rng(1).integers(0, 4, (5, 70, 35)).astype(np.uint8)
    o = O.encode_array(a, "uint8")
    assert o["forma"] == [5, 70, 35] and (O.decode_array(o) == a).all() and O.decode_array(o).dtype == np.uint8
    x = np.random.default_rng(2).normal(0, 10, (3, 4)).astype(np.float32)
    b = O.decode_array(O.encode_array(x, "int16", 0.1))
    assert np.abs(b - x).max() <= 0.05 + 1e-6
    assert json.loads(json.dumps(o)) == o                                   # pure JSON types


def test_ida_y_vuelta_por_disco():
    doc, lv, f = fake_doc()
    with tempfile.TemporaryDirectory() as d:
        p = O.write_json(doc, os.path.join(d, "pronostico.json"))
        back = O.read_json(p)
    assert back["esquema"] == "pronostico-3km" and back["version"] == 1
    for k in K.PELIGROS:
        assert (O.decode_array(back["peligros"][k]["niveles_grilla"]) == lv[k]).all(), k
    assert np.abs(O.decode_array(back["campos"]["T_C"]) - f["T_C"]).max() <= 0.05 + 1e-4
    assert back["lugares"] == json.loads(json.dumps(doc["lugares"]))
    assert len(back["lugares"]) == len(K.LUGARES) and len(back["horas_local"]) == 6
    assert back["horas_local"][0] == "2026-11-30T19:00-05:00"


def test_validacion_rechaza_documentos_malos():
    doc, lv, _ = fake_doc(con_campos=False)
    malos = []
    d1 = copy.deepcopy(doc); del d1["lugares"]; malos.append(d1)
    d2 = copy.deepcopy(doc); d2["peligros"]["helada"]["niveles_grilla"] = O.encode_array(np.full((6, 70, 35), 4, np.uint8)); malos.append(d2)
    d3 = copy.deepcopy(doc); d3["peligros"]["viento"]["niveles_grilla"] = O.encode_array(lv["viento"][:5]); malos.append(d3)
    d4 = copy.deepcopy(doc); d4["version"] = 2; malos.append(d4)
    d5 = copy.deepcopy(doc); d5["lugares"][0]["horario"]["T_C"] = d5["lugares"][0]["horario"]["T_C"][:3]; malos.append(d5)
    for i, m in enumerate(malos):
        try:
            O.validate(m)
        except AssertionError:
            continue
        raise AssertionError(f"documento malo {i} pasó la validación")
    assert O.validate(doc) == 6


def test_mezcla_del_producto_igual_a_assemble_de_C15a():
    """At the scored hours the product blend is bh_repro.assemble (the C15a recipe) with members [ens, ridge]
    (ridge = GLtau30 by default, or FBn3)."""
    sys.path.insert(0, str(K.ROOT / "train" / "nb"))
    try:
        from bh_repro import assemble
    except ImportError as e:                                                # pragma: no cover
        raise unittest.SkipTest(f"train/nb/bh_repro.py no disponible: {e}")
    from app.engine.model import combine
    rng = np.random.default_rng(3)
    t = np.array([f"20240701{h:02d}" for h in range(24)] + [f"20240702{h:02d}" for h in range(24)])
    mk = lambda: np.stack([rng.uniform(-5, 105, (48, 70, 35)), rng.uniform(260, 295, (48, 70, 35)),
                           rng.normal(0, 5, (48, 70, 35)), rng.normal(0, 5, (48, 70, 35))], -1).astype(np.float32)
    ens, fb = mk(), mk()
    m0 = np.array([k.endswith("00") for k in t])
    H0 = mk()[m0]
    Q = assemble([ens, fb], [K.PESO_UNET, K.PESO_RIDGE], H0, t, np.array(K.ALPHA00))
    P = combine(ens, fb, H0, m0)
    sc = np.array([int(k[-2:]) % 3 == 0 for k in t])
    assert np.abs(P[sc] - Q[sc]).max() < 1e-4
    assert np.isfinite(P).all() and P[..., 0].min() >= 0 and P[..., 0].max() <= 100
