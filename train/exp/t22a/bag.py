"""T22a round 2 (declared before scoring): setting-free AnEn member, to remove the setting-selection noise that sank
the cross-fitted grid of anen_grid.py.

  AnEnR (bag)  : equal mean over the 72 ridge-mode AnEn settings {1x1, 5x5, 10x5 tiles} x {lags 0 ; -1,0,1} x
                 {vw eq ; own x4} x {window 0, 1} x {K 10, 20, 40}: FBn3(target) + analog mean of (WRF - FBn3_oof).
                 No setting is selected; only blend weights are cross-fitted (xfit.py).
  hmean (ctrl) : FBn3(target) + per-pixel mean of (WRF - FBn3_oof) over all pool hours at the target's hour of day,
                 i.e. the analog member with K = whole pool (tests whether the analog selection matters at all).
Predictions cover every validation row (V1, VM pools nomay / fwd) and the test rows (pool = all training hours,
FBn3 = FBn3oof_full), saved float16 under out/t22a/ as <name>_<tag>_val.npy / <name>_full_test.npy; Gram files
bag_<fold>.npz / hmean_<fold>.npz for xfit.py.

  python train/exp/t22a/bag.py --folds V1 VMfwd VM test
"""
import argparse, itertools, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from lib import Data, Fold, pool_rows, tiles, analog_idx, OUT
from anen_grid import TILES, LAGS, vweights

KB = [10, 20, 40]
SETTINGS = list(itertools.product(TILES, LAGS, ["eq", "own"], [0, 1]))


def bag_member(D, pool, targets, Rp, base):
    """Mean over SETTINGS x KB of base + analog mean of Rp (pool residual fields, (npool,70,35,4))."""
    acc = np.zeros((len(targets), 70, 35, 4), np.float64)
    n = 0
    for tk, lk, vw, win in SETTINGS:
        for tile in tiles(*TILES[tk]):
            r, c = tile
            rs, cs_ = slice(r[0], r[-1] + 1), slice(c[0], c[-1] + 1)
            idx = {}
            for v in range(4):
                key = 0 if vw == "eq" else v
                if key not in idx:
                    idx[key] = analog_idx(D, pool, targets, LAGS[lk], tile, 1, vweights(vw, v), win, max(KB))[0]
                I = idx[key]
                for s0 in range(0, len(targets), 128):
                    sl = slice(s0, s0 + 128)
                    cs = np.cumsum(Rp[:, rs, cs_, v][I[sl]], 1, dtype=np.float32)
                    for k in KB:
                        acc[sl, rs, cs_, v] += cs[:, min(k, cs.shape[1]) - 1] / min(k, cs.shape[1])
        n += len(KB)
    P = (acc / n).astype(np.float32) + base
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P, n


def hmean_member(D, pool, targets, Rp, base):
    P = np.empty((len(targets), 70, 35, 4), np.float32)
    hp, ht = D.hall[pool], D.hall[targets]
    for h in range(24):
        m = ht == h
        if m.any():
            P[m] = Rp[hp == h].mean(0)
    P += base
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=["V1", "VMfwd", "VM", "test"])
    a = ap.parse_args()
    t0 = time.time()
    D = Data()
    for fk in a.folds:
        fold = {"V1": "V1", "VM": "VM", "VMfwd": "VM", "test": "test"}[fk]
        ctx = {"V1": "V1", "VM": "VM", "test": "full"}[fold]
        pool = pool_rows(D, fold, "fwd" if fk == "VMfwd" else "nomay")
        F = D.oof(ctx)
        Rp = D.Y[pool] - F[pool].astype(np.float32)
        if fold == "test":
            targets = np.arange(D.ntr, D.N)
            base = F[targets].astype(np.float32)
            del F
            Pb, n = bag_member(D, pool, targets, Rp, base)
            np.save(f"{OUT}/AnEnR_full_test.npy", Pb.astype(np.float16))
            np.save(f"{OUT}/hmean_full_test.npy", hmean_member(D, pool, targets, Rp, base).astype(np.float16))
            print(fk, "pool", len(pool), "members", n, f"{(time.time() - t0) / 60:.1f} min", flush=True)
            continue
        Fo = Fold(D, fold)
        assert not np.isin(pool, Fo.vrows).any()
        targets = Fo.vrows
        base = F[targets].astype(np.float32)
        del F
        fb_ok = np.abs(base - Fo.fb).max()                                     # FBn3oof fold rows == T13 FBn3 file
        assert fb_ok < 0.1, fb_ok
        Pb, n = bag_member(D, pool, targets, Rp, base)
        Ph = hmean_member(D, pool, targets, Rp, base)
        tag = fk.lower()
        np.save(f"{OUT}/AnEnR_{tag}_val.npy", Pb.astype(np.float16))
        np.save(f"{OUT}/hmean_{tag}_val.npy", Ph.astype(np.float16))
        G0 = Fo.gram([])
        for name, P in (("bag", Pb), ("hmean", Ph)):
            out = f"{OUT}/{name}_{fk}.npz"
            assert not os.path.exists(out), out
            np.savez(out, G0=G0, keys=np.array([name]), cols=np.array([Fo.cross(Fo.err(P))]), pool_n=len(pool))
        print(fk, "pool", len(pool), "members", n, "max|FBn3oof-FBn3|", float(fb_ok),
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
        del Fo, Rp, Pb, Ph
