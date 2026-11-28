"""T30 lever 1: hour-local grouped ridges (train/exp/t29/zoo.py) with the top-k principal components of the whole-domain
GFS state as extra features shared by every group ("domain-state" members).

Domain state of row i: the raw GFS X (17 x 13 x 4 = 884 values) at lags -2..2 (common.lag_index per period, as zoo.py)
concatenated -> 4420 values; standardised with the mean / sd of the FIT rows only; PCA (SVD) of the standardised fit
rows; whitened scores of the top k components (score / (s_k / sqrt(n_fit))) for every row.  Nothing about a fold's
validation WRF is used (the PCA sees only GFS of the fold's training rows; the ridge only the training rows' WRF).
The k scores are appended to every group's design matrix of the base member (after the hour harmonics for the global
member) and go through the same weighted standardisation and penalty as the other features; everything else is
zoo.member unchanged (k = 0 reproduces zoo.member exactly; checked against train/exp/out/t29/m_<base>_<fold>.npy).

Pre-registered members: base in {HLb, HLd_tau30, GLtau30} x k in {10, 20, 40}.

Output (out/t30/): per fold and member  d_<base>_pc<k>_<fold>.npy = float16 (new - base) at the scored hours only
(rows rows_<fold>.npy = positions of the scored rows inside the fold's prediction rows), pcz_<fold>.json (base checks,
seconds, RSS); for --fold full also m_<base>_full.npy (float16 base member at the scored test rows).  The member itself is base + delta; storing the delta keeps float16 precision on a small quantity.

  OPENBLAS_NUM_THREADS=1 python train/exp/t30/pcz.py --fold V1 [--bases HLb ...] [--ks 10 20 40]
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "t29"), os.path.join(HERE, "..", "..")]
import numpy as np
import zoo
from zoo import Context, ZOO, SCORED, rss_mb, compare

OUT = os.path.normpath(os.path.join(HERE, "..", "out"))
BASES = ("HLb", "HLd_tau30", "GLtau30")
KS = (10, 20, 40)
PC_LAGS = (-2, -1, 0, 1, 2)


def domain_pcs(ctx, fit_rows, k, lags=PC_LAGS):
    """(n_all, k) whitened top-k PC scores of the standardised whole-domain GFS state at `lags`; mean, sd and the
    PCA are fitted on `fit_rows` only (training rows)."""
    li = ctx.lag_rows(lags)
    Xf = ctx.X.reshape(len(ctx.X), -1)
    A = np.concatenate([Xf[li[:, l]] for l in range(len(lags))], 1).astype(np.float64)
    mu = A[fit_rows].mean(0)
    sd = A[fit_rows].std(0) + 1e-6
    A -= mu
    A /= sd
    _, S, Vt = np.linalg.svd(A[fit_rows], full_matrices=False)
    sc = (A @ Vt[:k].T) / (S[:k] / np.sqrt(len(fit_rows)))
    return sc, (S[:k] ** 2).sum() / (S ** 2).sum()


def member(ctx, tri, pri, lags=(-2, -1, 0, 1, 2), ns=3, sig=None, tau=None, lam=0.03, extra=None):
    """zoo.member with optional extra (n_all, k) features shared by every group (extra=None == zoo.member)."""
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
        if extra is not None:
            A = np.c_[A, extra]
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
    P[~done] = np.nan
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def fit_members(ctx, fold, bases, ks, log=print):
    """-> (base predictions {base: P}, deltas {(base, k): P_new - P_base}, info)."""
    tri, pri = ctx.rows(fold)
    info = {"secs": {}, "pc_var_frac": {}}
    pcs = {}
    for k in ks:
        pcs[k], fr = domain_pcs(ctx, tri, k)
        info["pc_var_frac"][k] = round(float(fr), 4)
    Pb, D = {}, {}
    for b in bases:
        t0 = time.time()
        Pb[b] = member(ctx, tri, pri, **ZOO[b])
        info["secs"][b] = round(time.time() - t0, 1)
        log(f"{fold} {b} {info['secs'][b]}s rss {rss_mb():.0f} MB")
        for k in ks:
            t0 = time.time()
            D[(b, k)] = member(ctx, tri, pri, extra=pcs[k], **ZOO[b]) - Pb[b]
            info["secs"][f"{b}_pc{k}"] = round(time.time() - t0, 1)
            log(f"{fold} {b}+pc{k} {info['secs'][f'{b}_pc{k}']}s rss {rss_mb():.0f} MB")
    return Pb, D, info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True, choices=["V1", "VM", "full"])
    ap.add_argument("--bases", nargs="+", default=list(BASES))
    ap.add_argument("--ks", nargs="+", type=int, default=list(KS))
    ap.add_argument("--out-dir", default=os.path.join(OUT, "t30"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rep_path = f"{a.out_dir}/pcz_{a.fold}.json"
    assert not os.path.exists(rep_path), f"{rep_path} exists"
    t0 = time.time()
    ctx = Context()
    Pb, D, info = fit_members(ctx, a.fold, a.bases, a.ks, log=lambda s: print(s, flush=True))
    _, pri = ctx.rows(a.fold)
    m = np.isin(ctx.hh[pri], SCORED)
    rows = np.flatnonzero(m)
    np.save(f"{a.out_dir}/rows_{a.fold}.npy", rows)
    rep = {"fold": a.fold, "bases": a.bases, "ks": a.ks, "n_fit": int(len(ctx.rows(a.fold)[0])), "n_pred": int(len(pri)),
           "threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}, **info}
    if a.fold != "full":
        rep["base_vs_t29"] = {b: compare(P, np.load(f"{OUT}/t29/m_{b}_{a.fold}.npy"), m) for b, P in Pb.items()}
    else:                                   # t29 kept no full-data members: store the bases (scored rows, float16)
        for b, P in Pb.items():
            assert np.isfinite(P[m]).all()
            np.save(f"{a.out_dir}/m_{b}_full.npy", P[m].astype(np.float16))
    rep["delta_rms_scored"] = {}
    for (b, k), Dk in D.items():
        assert np.isfinite(Dk[m]).all()
        np.save(f"{a.out_dir}/d_{b}_pc{k}_{a.fold}.npy", Dk[m].astype(np.float16))
        rep["delta_rms_scored"][f"{b}_pc{k}"] = np.sqrt((Dk[m].astype(np.float64) ** 2).mean((0, 1, 2))).round(4).tolist()
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    rep["max_rss_mb"] = round(rss_mb())
    json.dump(rep, open(rep_path, "w"), indent=1)
    print(json.dumps(rep, indent=1), flush=True)
