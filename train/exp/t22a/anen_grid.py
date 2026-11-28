"""T22a variant (i): analog-ensemble (AnEn) member, grid over its settings, Gram columns per setting and fold.

For each scored validation hour and each WRF tile, the K pool hours with the most similar raw GFS (tile cells +-1
GFS cell, 4 variables, given lags; standardized per feature; predictor-variable weights vw) whose hour of day is
within +-window h; the member predicts the analog mean of the WRF field (raw), of WRF - GFS_interp (res) or of
WRF - FBn3_oof (ridge) added to the target's own base (see lib.py).  Delle Monache et al. 2013 (MWR 141, 3498);
Rozoff & Alessandrini 2022; R17.

Grid: tiles {1x1 (domain), 5x5, 10x5} x lags {0 ; -1,0,1} x vw {eq ; own x4} x window {0, 1} x K {5..80} x mode.
Output: out/t22a/grid_i_<fold>.npz with the base Gram (ens, FBn3) and one (4,3) Gram column per member setting.
Scoring and the cross-fit are in xfit.py.

  python train/exp/t22a/anen_grid.py --folds V1 VM VMfwd
"""
import argparse, itertools, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from lib import Data, Fold, pool_rows, tiles, analog_idx, OUT, C

KS = [5, 10, 20, 40, 80]
MODES = ["raw", "res", "ridge"]
TILES = {"1x1": (1, 1), "5x5": (5, 5), "10x5": (10, 5)}
LAGS = {"l0": (0,), "l3": (-1, 0, 1)}
VW = ["eq", "own"]
WINDOWS = [0, 1]


def vweights(scheme, v):
    w = np.ones(4)
    if scheme == "own":
        w[v] = 4.0
    return w


def fields(D, fold, pool, targets):
    """Pool residual fields per mode (raw reads D.Y through the pool index) and the targets' bases."""
    ctx = {"V1": "V1", "VM": "VM", "test": "full"}[fold]
    F = D.oof(ctx)
    T = {"raw": None, "res": D.Y[pool] - D.Gall[pool], "ridge": D.Y[pool] - F[pool].astype(np.float32)}
    base = {"raw": None, "res": D.Gall[targets], "ridge": F[targets].astype(np.float32)}
    del F
    return T, base


def tile_preds(D, T, base, pool, targets, tile, lag_key, vw, window, ks, modes):
    """Yield (v, mode, K, pred (nt, nr, nc)) for one tile (RH clipped)."""
    r, c = tile
    rs, cs_ = slice(r[0], r[-1] + 1), slice(c[0], c[-1] + 1)
    idx_v = {}
    for v in range(4):
        key = 0 if vw == "eq" else v
        if key not in idx_v:
            idx_v[key] = analog_idx(D, pool, targets, LAGS[lag_key], tile, 1, vweights(vw, v), window, max(ks))[0]
        I = idx_v[key]                                                         # (nt, kmax)
        for m in modes:
            if m == "raw":
                g = D.Y[:, rs, cs_, v][pool[I]]
                b = 0.0
            else:
                g = T[m][:, rs, cs_, v][I]                                     # (nt, kmax, nr, nc)
                b = base[m][:, rs, cs_, v]
            cs = np.cumsum(g, 1, dtype=np.float32)
            for k in ks:
                kk = min(k, cs.shape[1])                                       # small pools (VMfwd, window 0): K capped
                p = cs[:, kk - 1] / kk + b
                if v == 0:
                    p = np.clip(p, 0, 100)
                yield v, m, k, p


def member_cols(D, Fo, T, base, pool, targets, tile_key, lag_key, vw, window, ks, modes):
    """Gram columns (4,3) [e.ens, e.FBn3, e.e] / n of each (mode, K) member, accumulated tile by tile; the 00 UTC
    wind fix (alpha 0.5) is applied to U, V exactly as Fold.err_scored does."""
    acc = {(m, k): np.zeros((4, 3)) for m in modes for k in ks}
    h0 = Fo.tv[Fo.sm]
    h0 = np.array([int(x[-2:]) == 0 for x in h0])
    lin = Fo.lin[Fo.sm]
    Ys = Fo.Yv[Fo.sm]
    for tile in tiles(*TILES[tile_key]):
        r, c = tile
        rs, cs_ = slice(r[0], r[-1] + 1), slice(c[0], c[-1] + 1)
        for v, m, k, p in tile_preds(D, T, base, pool, targets, tile, lag_key, vw, window, ks, modes):
            if v >= 2:
                p = p.copy()
                p[h0] = 0.5 * p[h0] + 0.5 * lin[h0][:, rs, cs_, v - 2]
            e = (p - Ys[:, rs, cs_, v]).astype(np.float64)
            a = acc[(m, k)]
            a[v, 0] += (e * Fo.E[0][:, rs, cs_, v]).sum()
            a[v, 1] += (e * Fo.E[1][:, rs, cs_, v]).sum()
            a[v, 2] += (e * e).sum()
    n = len(targets) * 70 * 35
    return {key: a / n for key, a in acc.items()}


def predict_full(D, T, base, pool, targets, tile_key, lag_key, vw, window, k, mode):
    """Full (len(targets),70,35,4) prediction of one member setting (no fix)."""
    P = np.empty((len(targets), 70, 35, 4), np.float32)
    for tile in tiles(*TILES[tile_key]):
        r, c = tile
        for v, m, kk, p in tile_preds(D, T, base, pool, targets, tile, lag_key, vw, window, [k], [mode]):
            P[:, r[0]:r[-1] + 1, c[0]:c[-1] + 1, v] = p
    return P


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=["V1", "VM", "VMfwd"])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    D = Data()
    for fk in a.folds:
        fold = "VM" if fk.startswith("VM") else "V1"
        out = f"{OUT}/grid_i_{fk}.npz"
        assert not os.path.exists(out), out
        Fo = Fold(D, fold)
        pool = pool_rows(D, fold, "fwd" if fk == "VMfwd" else "nomay")
        assert not np.isin(pool, Fo.vrows).any()                            # no validation hour in the pool
        T, base = fields(D, fold, pool, Fo.srows)
        G0 = Fo.gram([])
        if fk == a.folds[0]:                                                 # consistency: tiled path == full path
            pf = predict_full(D, T, base, pool, Fo.srows, "5x5", "l3", "own", 1, 20, "res")
            c_full = Fo.cross(Fo.err_scored(pf))
            c_tile = member_cols(D, Fo, T, base, pool, Fo.srows, "5x5", "l3", "own", 1, [20], ["res"])[("res", 20)]
            assert np.allclose(c_full, c_tile, rtol=1e-4), (c_full, c_tile)
            print("tiled Gram == full-field Gram", flush=True)
        keys, cols = [], []
        for tk, lk, vw, win in itertools.product(TILES, LAGS, VW, WINDOWS):
            for (m, k), col in member_cols(D, Fo, T, base, pool, Fo.srows, tk, lk, vw, win, KS, MODES).items():
                keys.append(f"{m}|{tk}|{lk}|{vw}|w{win}|K{k}")
                cols.append(col)
            print(fk, tk, lk, vw, win, f"{(time.time() - t0) / 60:.1f} min", flush=True)
        np.savez(out, G0=G0, keys=np.array(keys), cols=np.array(cols), pool_n=len(pool))
        print("saved", out, len(keys), flush=True)
        del Fo, T, base
