"""T29: hour-local grouped ridge zoo (clean port of the T28 reference train/exp/t28/gr_full.py, `member` / `ZOO`).

Every WRF pixel is assigned its nearest GFS cell (same gi, gj as fam_b.py / h00.nearest_cells); the pixels that share a
cell form a group (40 groups) and share one design matrix:
  features : the 4 raw GFS variables on the ns x ns cells around the group's cell (edge-clipped) at every lag
             (lags from common.lag_index, computed per period: train and test separately); global-slope members
             (sig=None) also get 3 hour harmonics
  target   : Y - gfs_to_wrf(X) at lag 0, all 4 variables and all pixels of the group at once
  fit      : for every scored hour h (00, 03, ..., 21 UTC) a weighted ridge over all fitting hours,
             weight = exp(-0.5 (dh / sig)^2) * exp(-(age in days) / tau)  (dh = circular hour distance to h; age vs the
             last fitting time); rows below 1e-4 of the maximum weight dropped; features standardised with the
             weighted mean / sd (+1e-6); weighted, unpenalised intercept; penalty lam * sum(w) * I; float64 solve.
             sig=None: one global fit over all hours (recency weights only) applied to every prediction hour.
  output   : (len(pri), 70, 35, 4) float32, RH clipped to [0, 100]; only the scored hours are predicted, the other
             hours are NaN (never use them).

zoo8 = equal mean of the 7 ZOO members and FBn3 (the existing fam2 file of the same fold / full data, RH clipped),
RH clipped to [0, 100].

Determinism: no randomness; the only solver is numpy.linalg.solve in float64, so a refit reproduces the predictions up
to BLAS summation order (~1e-12 relative); the T28 arrays computed in another process match to float16 rounding.

  python train/exp/t29/zoo.py --fold V1|VM|full --out-dir train/exp/out/t29 [--ref-dir /tmp/fable]
     V1 / VM : fit on the fold's training rows, predict its validation rows; saves m_<name>_<fold>.npy (float16) and
               zoo8_<fold>.npy (float32, from the float32 members); compares with the T28 arrays (scored hours)
     full    : fit on all 2,935 training hours, predict the test; saves zoo8_full_test.npy (float32) and compares it
               with train/exp/out/t28/zoo8_full_test.npy
"""
import argparse, json, os, resource, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..")]
import numpy as np
import pandas as pd
from common import load, splits, gfs_to_wrf, hours, lag_index

OUT = os.path.normpath(os.path.join(HERE, "..", "out"))
ZOO = {"HLa": dict(sig=1.0, lam=0.1),
       "HLb": dict(sig=2.0, lam=0.03),
       "HLc5": dict(sig=2.0, lam=0.1, ns=5),
       "HLd_tau30": dict(sig=2.0, lam=0.1, tau=30.),
       "HLg_lag6": dict(sig=2.0, lam=0.1, lags=(-6, -3, -1, 0, 1, 3, 6)),
       "GLtau30": dict(lam=0.03, tau=30.),
       "HLf_lag0": dict(sig=2.0, lam=0.03, lags=(0,))}
FBN3 = {"V1": f"{OUT}/fam2/FBn3_v1_val.npy", "VM": f"{OUT}/fam2/FBn3_vm_val.npy", "full": f"{OUT}/fam2/FBn3_full_test.npy"}
SCORED = tuple(range(0, 24, 3))


class Context:
    """Train + test arrays shared by every member fit (train rows 0..ntr-1, then the test rows)."""

    def __init__(self, d=None):
        d = load() if d is None else d
        self.d = d
        self.ntr = len(d["ttr"])
        self.X = np.concatenate([d["Xtr"], d["Xte"]])
        self.t = np.concatenate([d["ttr"], d["tte"]])
        n = len(self.t)
        self.hh = hours(self.t)
        self.G = gfs_to_wrf(self.X, d).reshape(n, -1, 4)                    # interpolated GFS (n, 2450, 4) float32
        self.Yf = d["Ytr"].reshape(self.ntr, -1, 4)
        gi = np.abs(d["wlat"][:, None] - d["glat"][None]).argmin(1)
        gj = np.abs(d["wlon"][:, None] - d["glon"][None]).argmin(1)
        self.PI, self.PJ = [a.ravel() for a in np.meshgrid(gi, gj, indexing="ij")]
        self.gid = self.PI * 13 + self.PJ
        self.groups = np.unique(self.gid)
        self.tsd = (pd.to_datetime(self.t, format="%Y%m%d%H") - pd.Timestamp("2024-02-18")).total_seconds().values / 86400.
        ang = 2 * np.pi * self.hh / 24
        self.harm = np.stack([f(k * ang) for k in (1, 2, 3) for f in (np.sin, np.cos)], 1)
        self._lags = {}

    def lag_rows(self, lags):
        """(n, len(lags)) row index of t + lag, per period (train and test separately), as gr_full.py."""
        lags = tuple(lags)
        if lags not in self._lags:
            self._lags[lags] = np.concatenate([lag_index(self.d["ttr"], list(lags)),
                                               lag_index(self.d["tte"], list(lags)) + self.ntr])
        return self._lags[lags]

    def rows(self, fold):
        """(fit rows, prediction rows) for V1 / VM (validation rows of the training period) or full (test rows)."""
        if fold == "full":
            return np.arange(self.ntr), np.arange(self.ntr, len(self.t))
        tr, va = splits(self.d["ttr"])[fold]
        return np.flatnonzero(tr), np.flatnonzero(va)


def member(ctx, tri, pri, lags=(-2, -1, 0, 1, 2), ns=3, sig=None, tau=None, lam=0.03):
    """One zoo member fitted on rows `tri` (training rows only: they index ctx.Yf), predicting rows `pri`."""
    assert tri.max() < ctx.ntr, "fit rows must be training rows"
    li = ctx.lag_rows(lags)
    P = ctx.G[pri].copy()
    rec = np.ones(len(tri)) if tau is None else np.exp(-(ctx.tsd[tri].max() - ctx.tsd[tri]) / tau)
    off = range(-(ns // 2), ns // 2 + 1)
    done = np.zeros(len(pri), bool)
    for g in ctx.groups:
        pix = np.flatnonzero(ctx.gid == g)
        i0, j0 = ctx.PI[pix[0]], ctx.PJ[pix[0]]
        A = np.concatenate([ctx.X[li[:, l]][:, np.clip(i0 + di, 0, 16), np.clip(j0 + dj, 0, 12)]
                            for l in range(len(lags)) for di in off for dj in off], 1).astype(np.float64)
        if sig is None:
            A = np.c_[A, ctx.harm]
        Rt_all = (ctx.Yf[np.ix_(tri, pix)] - ctx.G[np.ix_(tri, pix)]).reshape(len(tri), -1).astype(np.float64)
        for h in ([None] if sig is None else SCORED):
            if h is None:
                w = rec
                pm = np.isin(ctx.hh[pri], SCORED)
            else:
                dh = np.minimum((ctx.hh[tri] - h) % 24, (h - ctx.hh[tri]) % 24)
                w = rec * np.exp(-0.5 * (dh / sig) ** 2)
                pm = ctx.hh[pri] == h
            if not pm.any():
                continue
            sel = w > 1e-4 * w.max()
            ww, At, Rt = w[sel], A[tri][sel], Rt_all[sel]
            sw = ww.sum()
            mu = (ww[:, None] * At).sum(0) / sw
            sd = np.sqrt((ww[:, None] * (At - mu) ** 2).sum(0) / sw) + 1e-6
            Z = (At - mu) / sd
            rm = (ww[:, None] * Rt).sum(0) / sw
            Zw = Z * ww[:, None]
            coef = np.linalg.solve(Zw.T @ Z + lam * sw * np.eye(Z.shape[1]), Zw.T @ (Rt - rm))
            P[np.ix_(np.flatnonzero(pm), pix)] += (((A[pri][pm] - mu) / sd) @ coef + rm).reshape(pm.sum(), len(pix), 4)
            done |= pm
    P = P.reshape(len(pri), 70, 35, 4)
    P[~done] = np.nan                                                  # unscored hours: not predicted
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def load_fbn3(fold):
    F = np.load(FBN3[fold]).astype(np.float32)
    F[..., 0] = np.clip(F[..., 0], 0, 100)
    return F


def zoo8(members, fbn3):
    """Equal mean of the 7 ZOO members (float32) and FBn3, RH clipped; NaN at unscored hours."""
    assert len(members) == len(ZOO)
    Z = fbn3.astype(np.float32).copy()
    for P in members:
        Z += P
    Z /= 8
    Z[..., 0] = np.clip(Z[..., 0], 0, 100)
    return Z


def fit_zoo(ctx, fold, log=print):
    """All 7 members for a fold ('V1', 'VM') or the full data ('full') -> ({name: P}, zoo8, seconds per member)."""
    tri, pri = ctx.rows(fold)
    Ms, secs = {}, {}
    for n, c in ZOO.items():
        t0 = time.time()
        Ms[n] = member(ctx, tri, pri, **c)
        secs[n] = round(time.time() - t0, 1)
        log(f"{fold} {n} {secs[n]}s rss {rss_mb():.0f} MB")
    return Ms, zoo8(list(Ms.values()), load_fbn3(fold)), secs


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def compare(P, ref, m):
    """Max |P - ref| per variable on rows m, raw and after rounding P to float16 (ref may be float16)."""
    a, b = P[m].astype(np.float64), ref[m].astype(np.float64)
    a16 = P[m].astype(np.float16).astype(np.float64)
    return {"max_abs": np.abs(a - b).max((0, 1, 2)).round(6).tolist(),
            "max_abs_after_f16": np.abs(a16 - b).max((0, 1, 2)).round(6).tolist(),
            "frac_f16_equal": float((a16 == b).mean()),
            "finite": bool(np.isfinite(a).all())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True, choices=["V1", "VM", "full"])
    ap.add_argument("--out-dir", default=os.path.join(OUT, "t29"))
    ap.add_argument("--ref-dir", default="/tmp/fable", help="T28 member arrays m_<name>_<fold>.npy, if still present")
    ap.add_argument("--tag", default="", help="suffix for the output files (e.g. a determinism rerun)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rep_path = f"{a.out_dir}/zoo_{a.fold}{a.tag}.json"
    assert not os.path.exists(rep_path), f"{rep_path} exists"
    t0 = time.time()
    ctx = Context()
    Ms, Z, secs = fit_zoo(ctx, a.fold, log=lambda s: print(s, flush=True))
    _, pri = ctx.rows(a.fold)
    m = np.isin(ctx.hh[pri], SCORED)
    rep = {"fold": a.fold, "seconds_per_member": secs, "n_fit": int(len(ctx.rows(a.fold)[0])), "n_pred": int(len(pri)),
           "threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
           "means_scored_hours": dict(zip(["RH", "T", "U", "V"], Z[m].mean((0, 1, 2)).round(4).tolist()))}
    if a.fold == "full":
        ref = np.load(f"{OUT}/t28/zoo8_full_test.npy")
        rep["zoo8_vs_t28"] = compare(Z, ref, m)
        np.save(f"{a.out_dir}/zoo8_full_test{a.tag}.npy", Z)
    else:
        rep["members_vs_t28"] = {}
        for n, P in Ms.items():
            f = f"{a.ref_dir}/m_{n}_{a.fold}.npy"
            rep["members_vs_t28"][n] = compare(P, np.load(f), m) if os.path.exists(f) else "reference missing"
            np.save(f"{a.out_dir}/m_{n}_{a.fold}{a.tag}.npy", P.astype(np.float16))
        rep["zoo8_vs_t28"] = compare(Z, np.load(f"{OUT}/t28/zoo8_{a.fold}.npy"), m)
        np.save(f"{a.out_dir}/zoo8_{a.fold}{a.tag}.npy", Z)
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    rep["max_rss_mb"] = round(rss_mb())
    json.dump(rep, open(rep_path, "w"), indent=1)
    print(json.dumps(rep, indent=1), flush=True)
