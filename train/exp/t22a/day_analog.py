"""T22a variant (ii): analog per-day error correction.

For each target day, the K pool days whose whole-day GFS trajectory is closest (standardized per feature, per-variable
predictor weights) give the correction c = mean over the K analog days of the residual WRF - FBn3_oof
(train/exp/out/t23/FBn3oof_<ctx>.npz: out-of-fold by 5 date blocks), as
  pixd : daily-mean residual per pixel and variable (one field per day, added at every hour of the target day)
  pixh : residual per pixel, variable and hour of day (missing hours of a partial pool day fall back to the day mean)
  dom  : daily domain-mean residual per variable (a scalar per day and variable)
The candidate is blend + beta_v * c, blend = (1 - w) ens + w FBn3 with the 00 UTC fix (C11b analog); w and the
per-variable shrinkage beta_v in [0, 1.5] are fitted on the OTHER fold, and the setting (features, vw, K, kind) is
chosen on the other fold too.  Day features (hourly GFS, lag-free since the whole day is used):
  dm   : domain mean (GFS box covering the WRF grid +-1 cell) of each variable at each hour (96)
  quad : the same over the 4 quadrants of the box (384)
  dmean: daily-mean GFS field over the box (cells x 4)
Pools as lib.pool_rows (VM: non-May; VMfwd: Feb-Apr).  The E1 sizing (L54) says only the RH day-to-day part is
predictable across months (~+0.001), so this is the cheap check of that ceiling with an analog predictor.

  python train/exp/t22a/day_analog.py --folds V1 VM VMfwd
"""
import argparse, itertools, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from lib import Data, Fold, pool_rows, OUT, C, grid

KS = [1, 3, 5, 10, 20, 40]
FEATS = ["dm", "quad", "dmean"]
VW = ["eq", "own"]
KINDS = ["pixd", "pixh", "dom"]
BETAS = np.round(np.arange(0, 1.5001, 0.05), 2)
W1 = np.round(np.arange(0, 1.0001, 0.01), 2)


def day_table(D, rows):
    """Unique days of `rows` and, per day, the row index of every hour 0..23 (nearest available hour of that day)."""
    days = np.array([D.tall[r][:8] for r in rows])
    ud = np.unique(days)
    H = np.empty((len(ud), 24), np.int64)
    for i, dd in enumerate(ud):
        rr = rows[days == dd]
        hh = D.hall[rr]
        for h in range(24):
            H[i, h] = rr[np.abs(hh - h).argmin()]
    return ud, H


def day_feats(D, H, kind):
    i0, i1 = max(D.gi.min() - 1, 0), min(D.gi.max() + 1, 16)
    j0, j1 = max(D.gj.min() - 1, 0), min(D.gj.max() + 1, 12)
    X = D.Xall[:, i0:i1 + 1, j0:j1 + 1]                                         # (N, a, b, 4)
    if kind == "dm":
        f = X.mean((1, 2))[H]                                                   # (nd, 24, 4)
    elif kind == "quad":
        a, b = X.shape[1] // 2, X.shape[2] // 2
        q = [X[:, :a, :b], X[:, :a, b:], X[:, a:, :b], X[:, a:, b:]]
        f = np.concatenate([x.mean((1, 2))[H] for x in q], 1)                  # (nd, 96, 4)
    else:
        f = X[H].mean(1).reshape(len(H), -1, 4)                                 # (nd, cells, 4)
    return f.astype(np.float64)


def neighbours(fp, ft, vw, kmax):
    mu, sd = fp.mean(0), fp.std(0) + 1e-6
    s = np.sqrt(vw)[None, None] / sd
    A = ((fp - mu) * s).reshape(len(fp), -1)
    B = ((ft - mu) * s).reshape(len(ft), -1)
    Dm = (B ** 2).sum(1)[:, None] + (A ** 2).sum(1)[None] - 2 * B @ A.T
    return Dm.argsort(1)[:, :kmax]


def residuals(D, fold, pool):
    """Per pool day: hourly residual (nd,24,70,35,4) float32 (nearest hour fallback) and the day mean."""
    ctx = {"V1": "V1", "VM": "VM"}[fold]
    F = D.oof(ctx)
    ud, H = day_table(D, pool)
    R = np.empty((len(ud), 24, 70, 35, 4), np.float32)
    days = np.array([D.tall[r][:8] for r in pool])
    Rm = np.empty((len(ud), 70, 35, 4), np.float32)
    for i in range(len(ud)):
        R[i] = D.Y[H[i]] - F[H[i]].astype(np.float32)
        rr = pool[days == ud[i]]                                                 # the day's real hours only
        Rm[i] = (D.Y[rr] - F[rr].astype(np.float32)).mean(0)
    del F
    return ud, H, R, Rm


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=["V1", "VM", "VMfwd"])
    a = ap.parse_args()
    t0 = time.time()
    D = Data()
    for fk in a.folds:
        fold = "VM" if fk.startswith("VM") else "V1"
        out = f"{OUT}/day_ii_{fk}.npz"
        assert not os.path.exists(out), out
        Fo = Fold(D, fold)
        pool = pool_rows(D, fold, "fwd" if fk == "VMfwd" else "nomay")
        assert not np.isin(pool, Fo.vrows).any()
        ud, Hp, R, Rm = residuals(D, fold, pool)
        tud, Ht = day_table(D, Fo.vrows)
        sdays = np.array([D.tall[r][:8] for r in Fo.srows])
        tdi = np.searchsorted(tud, sdays)                                       # target-day index per scored row
        sh = D.hall[Fo.srows]
        G0 = Fo.gram([])
        keys, cols = [], []
        for fe, vw in itertools.product(FEATS, VW):
            fp, ft = day_feats(D, Hp, fe), day_feats(D, Ht, fe)
            nb = {}
            for v in range(4):
                w = np.ones(4)
                if vw == "own":
                    w[v] = 4.0
                key = 0 if vw == "eq" else v
                if key not in nb:
                    nb[key] = neighbours(fp, ft, w, max(KS))
            for kind, k in itertools.product(KINDS, KS):
                c = np.empty((len(Fo.srows), 70, 35, 4), np.float32)
                for v in range(4):
                    I = nb[0 if vw == "eq" else v][:, :k]                       # (ntd, k)
                    if kind == "pixd":
                        c[..., v] = Rm[..., v][I].mean(1)[tdi]
                    elif kind == "dom":
                        c[..., v] = Rm[..., v][I].mean((1, 2, 3))[tdi][:, None, None]
                    else:
                        Rv = R[..., v]
                        for s0 in range(0, len(tdi), 24):                       # chunks keep RSS bounded
                            sl = slice(s0, s0 + 24)
                            c[sl, ..., v] = Rv[I[tdi[sl]], sh[sl, None]].mean(1)
                keys.append(f"{kind}|{fe}|{vw}|K{k}")
                cols.append(Fo.cross(c))                                        # [c.e_ens, c.e_FBn3, c.c]
            print(fk, fe, vw, f"{(time.time() - t0) / 60:.1f} min", flush=True)
        np.savez(out, G0=G0, keys=np.array(keys), cols=np.array(cols), pool_days=len(ud))
        print("saved", out, len(keys), flush=True)
        del Fo, R, Rm
