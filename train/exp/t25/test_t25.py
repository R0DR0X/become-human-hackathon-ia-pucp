"""T25 self-checks on synthetic data (no competition data):  python train/exp/t25/test_t25.py

1. fitter.evaluate (Gram algebra) == common.score of the materialized prediction, for every scheme, with and
   without a 00 UTC model;  2. simplex_qp == a fine brute-force grid;  3. a fixed alpha (0, 0, .5, .5) with the
   model = wind map reproduces t8_eval.apply_fix;  4. cross-fitting never reads the scored fold's truth;
5. day_bootstrap with k = all days gives the full-fold difference with zero spread;  6. h00 ridge == the E1 formula.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", "..")]
import numpy as np
from common import score, hours
from t8_eval import apply_fix
import fitter as F
import h00 as H

rng = np.random.default_rng(0)


def times(day0, ndays):
    return np.array([f"202406{day0 + d:02d}{h:02d}" for d in range(ndays) for h in range(24)])


def fake_fold(day0, ndays=6, M=2):
    t = times(day0, ndays)
    Y = rng.normal(size=(len(t), 4, 3, 4)).astype(np.float32) * np.array([20, 2, 2, 2], np.float32)
    Ps = [(Y + rng.normal(scale=s, size=Y.shape) * np.array([20, 2, 2, 2])).astype(np.float32)
          for s in (0.5, 0.7, 0.9)[:M]]
    m = (Y + rng.normal(scale=0.3, size=Y.shape) * np.array([20, 2, 2, 2])).astype(np.float32)
    m[hours(t) != 0] = np.nan                    # the 00 UTC model only exists at 00 UTC
    return Ps, Y, t, m


def materialize(Ps, m, t, Cf):
    h = hours(t)
    out = np.zeros_like(Ps[0], dtype=np.float64)
    for b, hh in enumerate(F.SCORED):
        rows = h == hh
        for v in range(4):
            out[rows, ..., v] = sum(Cf[b, v, i] * Ps[i][rows, ..., v] for i in range(len(Ps)))
            if Cf.shape[-1] > len(Ps) and Cf[b, v, len(Ps)] != 0:
                out[rows, ..., v] += Cf[b, v, len(Ps)] * m[rows, ..., v]
    return out


def test_evaluate_matches_score():
    for M in (1, 2, 3):
        folds = {"A": fake_fold(1, M=M), "B": fake_fold(10, M=M)}
        for with_model in (False, True):
            st = {f: F.fold_stats(Ps, Y, t, m if with_model else None) for f, (Ps, Y, t, m) in folds.items()}
            for scheme in ("shared", "per_var", "per_hour_var"):
                res = F.fit_blend(st, scheme=scheme)
                for f, (Ps, Y, t, m) in folds.items():
                    Cf = res["folds"][f]["coef"]
                    assert np.allclose(Cf.sum(-1), 1) and (Cf >= -1e-12).all()
                    if not with_model or M == 0:
                        assert Cf.shape[-1] == M
                    else:
                        assert np.allclose(Cf[1:, :, M], 0)
                    direct = score(materialize(Ps, m, t, Cf), Y, t)[0]
                    assert abs(direct - res["folds"][f]["score"]) < 1e-9, (M, with_model, scheme, direct)


def test_simplex_qp():
    for K in (2, 3):
        A = rng.normal(size=(50, K)) + rng.normal(size=(50, 1)) * 2
        G = A.T @ A
        c = F.simplex_qp(G)
        g = F.simplex_grid(K, 0.005)
        brute = np.einsum("pi,ij,pj->p", g, G, g).min()
        assert c @ G @ c <= brute + 1e-12 and np.isclose(c.sum(), 1) and (c >= 0).all()


def test_fixed_alpha_is_wind_fix():
    Ps, Y, t, m = fake_fold(1)
    w = 0.2
    B = (1 - w) * Ps[0].astype(np.float64) + w * Ps[1]
    ref = score(apply_fix(B, t, m[..., 2:4].astype(np.float64), 0.5), Y, t)[0]
    st = F.fold_stats(Ps, Y, t, m)
    G, N = F.pool([st])
    Cf, _ = F.fit_coef(G, N, 2, True, "shared", alpha=(0, 0, .5, .5), w_fixed=[1 - w, w])
    assert abs(F.evaluate(st, Cf)[0] - ref) < 1e-9


def test_crossfit_blind_to_own_truth():
    a, b = fake_fold(1), fake_fold(10)
    st = {"A": F.fold_stats(a[0], a[1], a[2], a[3]), "B": F.fold_stats(b[0], b[1], b[2], b[3])}
    Y2 = a[1] + rng.normal(size=a[1].shape).astype(np.float32) * 5
    st2 = {"A": F.fold_stats(a[0], Y2, a[2], a[3]), "B": st["B"]}
    for scheme in ("shared", "per_var", "per_hour_var"):
        c1 = F.fit_blend(st, scheme=scheme)["folds"]["A"]["coef"]
        c2 = F.fit_blend(st2, scheme=scheme)["folds"]["A"]["coef"]
        assert np.array_equal(c1, c2), scheme


def test_bootstrap_all_days():
    Ps, Y, t, m = fake_fold(1)
    st = F.fold_stats(Ps, Y, t, m)
    G, N = F.pool([st])
    ca, _ = F.fit_coef(G, N, 2, True, "per_hour_var", shrink=0.0)
    cb, _ = F.fit_coef(G, N, 2, True, "shared", alpha=(0, 0, 0, 0), w_fixed=[1, 0])
    bs = F.day_bootstrap(st, ca, cb, k=len(st["days"]), draws=50)
    full = F.evaluate(st, ca)[0] - F.evaluate(st, cb)[0]
    assert abs(bs["mean"] - full) < 1e-12 and bs["sd"] < 1e-12


def test_h00_matches_e1_formula():
    d = {"wlat": np.linspace(-10, -9, 6), "wlon": np.linspace(-78, -77, 5),
         "glat": np.linspace(-8.5, -10.5, 5), "glon": np.linspace(-78.5, -76.5, 4)}
    n = 40
    X = rng.normal(size=(n, 5, 4, 4)).astype(np.float32) + np.array([60, 285, 0, 0], np.float32)
    Xg = rng.normal(size=(n, 6, 5, 4)).astype(np.float32) + np.array([60, 285, 0, 0], np.float32)
    Y = Xg * 0.5 + rng.normal(size=Xg.shape).astype(np.float32)
    m = H.fit_h00(d, Xg, np.arange(30), lam=0.01, X=X, Y=Y)
    P = H.predict_h00(m, X[30:], Xg[30:])
    gi, gj = H.nearest_cells(d)
    nb = lambda Xr, v: np.stack([Xr[:, np.clip(gi + a, 0, 4)][:, :, np.clip(gj + b, 0, 3), v]
                                 for a in (-1, 0, 1) for b in (-1, 0, 1)], -1)
    for v in range(4):                                    # /tmp/t24-e1/c_h00.py fit_pred, verbatim algebra
        Ftr = np.concatenate([Xg[:30], nb(X[:30], v)], -1).astype(np.float64)
        Fte = np.concatenate([Xg[30:], nb(X[30:], v)], -1).astype(np.float64)
        mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
        A, B = (Ftr - mu) / sd, (Fte - mu) / sd
        ytr = Y[:30][..., v].astype(np.float64)
        ym = ytr.mean(0)
        k = A.shape[-1]
        W = np.linalg.solve(np.einsum("nrci,nrcj->rcij", A, A) + 0.01 * 30 * np.eye(k),
                            np.einsum("nrci,nrc->rci", A, ytr - ym)[..., None])[..., 0]
        p = ym + np.einsum("nrci,rci->nrc", B, W)
        if v == 0:
            p = np.clip(p, 0, 100)
        assert np.allclose(P[..., v], p, atol=1e-4), v


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
