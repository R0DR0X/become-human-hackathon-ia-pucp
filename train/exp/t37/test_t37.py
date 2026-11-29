"""T37 unit checks: the fast hour-of-day moment solver equals a direct weighted ridge (t29 formulation), with and
without recency, graded penalty and the joint per-pixel block; humidity transforms round-trip.

  OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q train/exp/t37/test_t37.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import zoo37 as Z


def direct(A, pen, R, tri, pri, hq, hp, rec, sig, lam, B=None):
    """Reference: t29 zoo.member formulation on explicit rows (w = rec * k, rows w <= 1e-4 max dropped), per pixel
    (joint [A, B_p] ridge) if B."""
    P = np.full((len(pri), R.shape[1]), np.nan)
    for h in Z.SCORED:
        pm = np.flatnonzero(hp == h)
        if not len(pm):
            continue
        dh = np.minimum((hq - h) % 24, (h - hq) % 24)
        w = rec * np.exp(-0.5 * (dh / sig) ** 2)
        sel = w > 1e-4 * w.max()
        cols = [(A, pen, None)] if B is None else [
            (np.c_[A, B[:, p]], np.r_[pen, np.ones(B.shape[2])], p) for p in range(B.shape[1])]
        for M, pn, p in cols:
            ww, At = w[sel], M[tri][sel]
            Rt = R[sel] if p is None else R[sel][:, 4 * p:4 * p + 4]
            sw = ww.sum()
            mu = (ww[:, None] * At).sum(0) / sw
            sd = np.sqrt((ww[:, None] * (At - mu) ** 2).sum(0) / sw) + 1e-6
            Zm = (At - mu) / sd
            rm = (ww[:, None] * Rt).sum(0) / sw
            Zw = Zm * ww[:, None]
            coef = np.linalg.solve(Zw.T @ Zm + sw * np.diag(lam * pn), Zw.T @ (Rt - rm))
            out = ((M[pri][pm] - mu) / sd) @ coef + rm
            if p is None:
                P[pm] = out
            else:
                P[pm, 4 * p:4 * p + 4] = out
    return P


def _data(seed=0, nb=0):
    rng = np.random.default_rng(seed)
    n, k, npix = 24 * 12, 7, 3
    hh = np.tile(np.arange(24), 12)
    A = rng.normal(size=(n, k)) * rng.uniform(0.5, 30, k) + rng.uniform(-300, 300, k)
    B = rng.normal(size=(n, npix, nb)) * 3 + 5 if nb else None
    R = A[:, :3] @ rng.normal(size=(3, 4 * npix)) * 0.01 + rng.normal(size=(n, 4 * npix))
    if nb:
        R += (B[:, :, :1] * rng.normal(size=(1, npix, 4))).reshape(n, -1)
    tri, pri = np.arange(200), np.arange(200, n)
    return A, R[tri], B, tri, pri, hh


def test_fast_equals_direct_plain_recency_graded():
    A, R, _, tri, pri, hh = _data()
    pen = np.linspace(1, 10, A.shape[1])
    old = np.exp(-np.arange(len(tri))[::-1] / 20.)         # strong recency: the t29 row truncation bites
    for sig, rec in ((2.0, np.ones(len(tri))), (0.5, np.exp(-np.arange(len(tri))[::-1] / 50.)), (3.0, np.ones(len(tri))),
                     (2.0, old)):
        f = Z.fit_predict_group(A, pen, R, tri, pri, hh[tri], hh[pri], rec, sig, 0.1)
        d = direct(A, pen, R, tri, pri, hh[tri], hh[pri], rec, sig, 0.1)
        m = np.isin(hh[pri], Z.SCORED)
        assert np.isnan(f[~m]).all() and np.isfinite(f[m]).all()
        assert np.allclose(f[m], d[m], rtol=1e-7, atol=1e-7), np.abs(f[m] - d[m]).max()


def test_fast_equals_direct_pixel_block():
    A, R, B, tri, pri, hh = _data(1, nb=2)
    pen = np.ones(A.shape[1])
    rec = np.exp(-np.arange(len(tri))[::-1] / 30.)
    f = Z.fit_predict_group(A, pen, R, tri, pri, hh[tri], hh[pri], rec, 2.0, 0.1, B)
    d = direct(A, pen, R, tri, pri, hh[tri], hh[pri], rec, 2.0, 0.1, B)
    m = np.isin(hh[pri], Z.SCORED)
    assert np.allclose(f[m], d[m], rtol=1e-7, atol=1e-7), np.abs(f[m] - d[m]).max()


def test_humidity_round_trip():
    RH = np.linspace(0.5, 100, 200)
    T = np.linspace(260, 305, 200)
    for kind in ("td", "vp"):
        assert np.allclose(Z.to_rh(kind, Z.rh_to(kind, RH, T), T), RH, atol=1e-9)
    assert (Z.rh_to("td", RH, T) <= T + 1e-9).all()
    assert Z.to_rh("td", np.array([300.0]), np.array([290.0]))[0] == 100.0
