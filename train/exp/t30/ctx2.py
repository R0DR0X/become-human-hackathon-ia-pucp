"""T30 lever 2: whole-day GFS context second stage (Fable lever 3; reference train/exp/t28/s2lib.py `stage2`, a3.py).

Day context of row i: the raw GFS X (884 values) of the same UTC day at 00, 03, ..., 21 UTC (nearest-row fallback to
row i itself when an hour is missing, as a3.py `dayfeat`) -> 7072 values; standardised with the fit rows' mean / sd;
PCA of the standardised fit rows; whitened top-k scores.
Target: out-of-fold FBn3 residual R = Y - FBn3oof on the fit rows (train/exp/out/t23/FBn3oof_{v1,vm,full}.npz: every
training row of the context predicted by a ridge fitted on the other 5 contiguous date blocks; the fold's validation
WRF is never used).
Per scored target hour h (03, ..., 21 UTC; 00 UTC is left to the 00 UTC model) a ridge R ~ [F, 1] on the fit rows
with circular hour distance <= 1, penalty lam * n * I (intercept unpenalised); lam per variable chosen on the grid
LAMS by 5-block contiguous-day CV inside the fit rows (as s2lib.stage2).  The correction S is later added to the blend
at a pre-registered strength c at hours != 00 (then RH clip).

Fit rows: V1 / VM = the fold's training rows (before June / before May); full = all training rows -> test rows.
Pre-registered: k in {20, 40}.

Output (out/t30/): s2_day8pc<k>_<fold>.npy = float16 S at the scored rows of the prediction rows (rows_<fold>.npy
order; zero at 00 UTC), ctx2_<fold>.json (chosen lam, CV RMSE reduction, timings).

  OPENBLAS_NUM_THREADS=1 python train/exp/t30/ctx2.py --fold V1 [--ks 20 40]
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "t29"), os.path.join(HERE, "..", "..")]
import numpy as np
import pandas as pd
from zoo import Context, SCORED, rss_mb

OUT = os.path.normpath(os.path.join(HERE, "..", "out"))
LAMS = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]
KS = (20, 40)
TAG = {"V1": "v1", "VM": "vm", "full": "full"}


def day8(ctx):
    """(n_all, 8 * 884) GFS of the same UTC day at 00, 03, ..., 21 UTC (fallback: the row itself)."""
    Xf = ctx.X.reshape(len(ctx.X), -1)
    pos = {k: i for i, k in enumerate(ctx.t)}
    idx = np.array([[pos.get(s[:8] + f"{h:02d}", i) for h in SCORED] for i, s in enumerate(ctx.t)])
    return np.concatenate([Xf[idx[:, j]] for j in range(8)], 1), idx


def pcs(M, fit, k):
    mu = M[fit].mean(0)
    sd = M[fit].std(0) + 1e-6
    Z = (M - mu) / sd
    _, S, Vt = np.linalg.svd(Z[fit], full_matrices=False)
    return (Z @ Vt[:k].T) / (S[:k] / np.sqrt(len(fit)))


def stage2(ctx, F, tri, pri, R, win=1, lams=LAMS, nblk=5):
    """Per target hour ridge R ~ F on fit rows tri -> S (len(pri), 9800) float32 at scored hours != 00, chosen lam
    per variable and the CV SSE (lams, 4) vs the zero correction."""
    day = np.array([s[:8] for s in ctx.t])
    hh = ctx.hh
    k = F.shape[1]
    trd = np.unique(day[tri])
    blk = np.array_split(trd, nblk)
    cv = np.zeros((len(lams), 4))
    base = np.zeros(4)
    S = np.zeros((len(pri), R.shape[1]), np.float32)
    Rrow = {r: j for j, r in enumerate(tri)}

    def solve(rows):
        A = np.c_[F[rows], np.ones(len(rows))]
        B = R[[Rrow[r] for r in rows]].astype(np.float64)
        G, AB, n = A.T @ A, A.T @ B, len(rows)
        out = []
        for l in lams:
            reg = l * n * np.eye(k + 1)
            reg[-1, -1] = 0
            out.append(np.linalg.solve(G + reg, AB))
        return out

    W_by_h = {}
    for h in SCORED[1:]:
        dh = np.minimum((hh[tri] - h) % 24, (h - hh[tri]) % 24)
        fm = tri[dh <= win]
        for b in blk:
            inb = np.isin(day[fm], b)
            tst = tri[(hh[tri] == h) & np.isin(day[tri], b)]
            if not len(tst):
                continue
            Rt = R[[Rrow[r] for r in tst]].astype(np.float64)
            At = np.c_[F[tst], np.ones(len(tst))]
            for i, w in enumerate(solve(fm[~inb])):
                cv[i] += (((At @ w - Rt).reshape(len(tst), -1, 4)) ** 2).sum((0, 1))
            base += (Rt.reshape(len(tst), -1, 4) ** 2).sum((0, 1))
        W_by_h[h] = solve(fm)
    li = [int(np.argmin(cv[:, v])) for v in range(4)]
    for h, W in W_by_h.items():
        pm = np.flatnonzero(hh[pri] == h)
        if not len(pm):
            continue
        Ap = np.c_[F[pri[pm]], np.ones(len(pm))]
        pr = np.stack([(Ap @ W[li[v]]).reshape(len(pm), -1, 4)[..., v] for v in range(4)], -1)
        S[pm] = pr.reshape(len(pm), -1)
    return S, [lams[i] for i in li], (1 - np.sqrt(cv[li, range(4)] / base)).round(4).tolist()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True, choices=["V1", "VM", "full"])
    ap.add_argument("--ks", nargs="+", type=int, default=list(KS))
    ap.add_argument("--out-dir", default=os.path.join(OUT, "t30"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rep_path = f"{a.out_dir}/ctx2_{a.fold}.json"
    assert not os.path.exists(rep_path), f"{rep_path} exists"
    t0 = time.time()
    ctx = Context()
    tri, pri = ctx.rows(a.fold)
    z = np.load(f"{OUT}/t23/FBn3oof_{TAG[a.fold]}.npz")
    assert (z["t"][:ctx.ntr] == ctx.t[:ctx.ntr]).all() and str(z["split"]) == a.fold, (z["split"], a.fold)
    R = (ctx.Yf[tri].reshape(len(tri), -1) - z["P"][tri].astype(np.float32).reshape(len(tri), -1))
    del z
    D8, idx = day8(ctx)
    m = np.isin(ctx.hh[pri], SCORED)
    rows = np.flatnonzero(m)
    rp = f"{a.out_dir}/rows_{a.fold}.npy"
    if os.path.exists(rp):
        assert (np.load(rp) == rows).all()
    else:
        np.save(rp, rows)
    rep = {"fold": a.fold, "n_fit": int(len(tri)), "n_pred": int(len(pri)),
           "day8_fallback_frac": float(((idx == np.arange(len(idx))[:, None])
                                         & (ctx.hh[:, None] != np.array(SCORED)[None])).mean()),
           "threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}, "k": {}}
    for k in a.ks:
        t1 = time.time()
        F = pcs(D8, tri, k)
        S, lam, cvred = stage2(ctx, F, tri, pri, R)
        S = S.reshape(len(pri), 70, 35, 4)
        np.save(f"{a.out_dir}/s2_day8pc{k}_{a.fold}.npy", S[m].astype(np.float16))
        rep["k"][k] = {"lam_RH_T_U_V": lam, "cv_rmse_reduction_RH_T_U_V": cvred, "seconds": round(time.time() - t1, 1),
                       "S_rms_scored": np.sqrt((S[m].astype(np.float64) ** 2).mean((0, 1, 2))).round(4).tolist()}
        print(k, rep["k"][k], f"rss {rss_mb():.0f} MB", flush=True)
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    rep["max_rss_mb"] = round(rss_mb())
    json.dump(rep, open(rep_path, "w"), indent=1)
    print(json.dumps(rep, indent=1), flush=True)
