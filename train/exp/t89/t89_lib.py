"""T89 shared code (odd/tasks/model-iteration.md T89, S41, S42; rules in train/exp/t89/PREREG.md).

member89     = train/exp/t66/t66_lib.member66 (zoo43 a1 hour-local fits / zoo.member global fit, dry weights) with
               anchor-regression variants "anc<g>" (item a) and an optional RH clip switch.  "base" and "tau10" run the
               member66 arithmetic exactly (same order of operations).
anomaly_ctx  = the zoo Context with X, G, Yf replaced by their domain anomalies (item c).
apply_li     = item (c) member at weight w on the RH/T channels at 03-21 UTC.
vp_factor    = item (b) RH correction RH * [es(T_RHw) / es(T_blend)]^kappa.
"""
import os, sys, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t29"), os.path.join(HERE, "..", "t66"),
           os.path.join(HERE, "..", "t25")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import t66_lib as D6  # noqa: E402

NON0 = tuple(range(3, 24, 3))
GAMMAS = (0.0, 3.0, 10.0)
KAPPAS = (0.5, 1.0)
LI_W = 0.15
LI_W_INFO = (0.10, 0.25)
LI_CFG = dict(sig=2.0, lam=0.1, tau=30.)                       # zoo.ZOO["HLd_tau30"] (3x3 cells, lags -2..2)
BLOCK_DAYS = 10.0
ANC = {f"anc{int(g)}": g for g in GAMMAS}
SPECS = {"base": None, "tau10": D6.SPECS["tau10"], **{k: None for k in ANC}}
PASS_V1, PASS_V2, PASS_VM = 0.0003, 0.0, -0.0015


def anc_name(g):
    return f"anc{int(g)}"


def member89(ctx, tri, pri, names, lags=(-2, -1, 0, 1, 2), ns=3, sig=None, tau=None, lam=0.03, clip=True):
    """{name: (len(pri), 70, 35, 4) float32}, NaN outside 03..21 UTC, RH clipped if `clip`; names from SPECS."""
    assert tri.max() < ctx.ntr, "fit rows must be training rows"
    assert all(k in SPECS for k in names), names
    li = ctx.lag_rows(lags)
    rec = np.ones(len(tri)) if tau is None else np.exp(-(ctx.tsd[tri].max() - ctx.tsd[tri]) / tau)
    E = {k: D6.dry_weight(ctx, tri, SPECS[k]) for k in names if SPECS[k] is not None}
    blk = np.floor(ctx.tsd[tri] / BLOCK_DAYS + 1e-9).astype(np.int64)
    off = range(-(ns // 2), ns // 2 + 1)
    htr, hpr = ctx.hh[tri], ctx.hh[pri]
    keep = ~np.isin(htr, (0,))                                         # a1: 00 UTC rows out of the hour-local fits
    P = {k: ctx.G[pri].copy() for k in names}
    done = np.zeros(len(pri), bool)
    for g in ctx.groups:
        pix = np.flatnonzero(ctx.gid == g)
        i0, j0 = ctx.PI[pix[0]], ctx.PJ[pix[0]]
        A = np.concatenate([ctx.X[li[:, l]][:, np.clip(i0 + di, 0, 16), np.clip(j0 + dj, 0, 12)]
                            for l in range(len(lags)) for di in off for dj in off], 1).astype(np.float64)
        if sig is None:
            A = np.c_[A, ctx.harm]
        Atr, Apr = A[tri], A[pri]
        Rt_all = (ctx.Yf[np.ix_(tri, pix)] - ctx.G[np.ix_(tri, pix)]).reshape(len(tri), -1).astype(np.float64)
        for h in ([None] if sig is None else NON0):
            pm = np.isin(hpr, NON0) if h is None else hpr == h
            if not pm.any():
                continue
            if h is None:
                w0 = rec                                               # zoo.member: w = rec (all rows)
            else:
                w0 = rec * np.exp(-0.5 * (np.abs(htr - h) / sig) ** 2) * keep   # zoo43 a1 order of operations
            Ap = Apr[pm]
            ip = np.flatnonzero(pm)
            for k in names:
                w = w0 * E[k] if k in E else w0
                sel = w > 1e-4 * w.max()
                ww, At, Rt = w[sel], Atr[sel], Rt_all[sel]
                sw = ww.sum()
                mu = (ww[:, None] * At).sum(0) / sw
                sd = np.sqrt((ww[:, None] * (At - mu) ** 2).sum(0) / sw) + 1e-6
                Zs = (At - mu) / sd
                rm = (ww[:, None] * Rt).sum(0) / sw
                if k not in ANC:                                       # member66 arithmetic, unchanged
                    Zw = Zs * ww[:, None]
                    cf = np.linalg.solve(Zw.T @ Zs + lam * sw * np.eye(Zs.shape[1]), Zw.T @ (Rt - rm))
                else:                                                  # anchor regression (PREREG item a)
                    c = 1.0 - np.sqrt(ANC[k])
                    _, inv = np.unique(blk[sel], return_inverse=True)
                    nb = inv.max() + 1
                    Ind = np.zeros((len(ww), nb))
                    Ind[np.arange(len(ww)), inv] = ww
                    wb = Ind.sum(0)
                    R0 = Rt - rm
                    Zt = Zs - c * ((Ind.T @ Zs) / wb[:, None])[inv]
                    Rt0 = R0 - c * ((Ind.T @ R0) / wb[:, None])[inv]
                    Zw = Zt * ww[:, None]
                    cf = np.linalg.solve(Zw.T @ Zt + lam * sw * np.eye(Zt.shape[1]), Zw.T @ Rt0)
                P[k][np.ix_(ip, pix)] += (((Ap - mu) / sd) @ cf + rm).reshape(len(ip), len(pix), 4)
        done |= np.isin(hpr, NON0)
    out = {}
    for k in names:
        Q = P[k].reshape(len(pri), 70, 35, 4)
        Q[~done] = np.nan
        if clip:
            Q[..., 0] = np.clip(Q[..., 0], 0, 100)
        out[k] = Q
    return out


def anomaly_ctx(ctx):
    """Copy of the zoo Context view with domain anomalies: X - its 17x13 mean, G and Yf - their 2450-pixel means
    (per row and variable).  Shares groups, lags, hours and times with ctx."""
    X = ctx.X - ctx.X.mean((1, 2), keepdims=True)
    G = ctx.G - ctx.G.mean(1, keepdims=True)
    Yf = ctx.Yf - ctx.Yf.mean(1, keepdims=True)
    return types.SimpleNamespace(d=ctx.d, ntr=ctx.ntr, X=X.astype(np.float32), G=G.astype(np.float32),
                                 Yf=Yf.astype(np.float32), t=ctx.t, hh=ctx.hh, PI=ctx.PI, PJ=ctx.PJ, gid=ctx.gid,
                                 groups=ctx.groups, tsd=ctx.tsd, harm=ctx.harm, lag_rows=ctx.lag_rows)


def li_member(actx, tri, pri):
    """Item (c) member: anomaly prediction at 03-21 UTC (NaN elsewhere), recentred to zero domain mean."""
    A = member89(actx, tri, pri, ["base"], clip=False, **LI_CFG)["base"]
    return (A - A.mean((1, 2), keepdims=True)).astype(np.float32)


def apply_li(Q, A, m03, w, chans=(0, 1)):
    """Q + w (A - (Q - m(Q))) on chans at rows m03 (m = per-row domain mean); RH clipped."""
    Q = Q.copy()
    for v in chans:
        q = Q[m03][..., v].astype(np.float64)
        an = q - q.mean((1, 2), keepdims=True)
        Q[m03, ..., v] = (q + w * (A[m03][..., v].astype(np.float64) - an)).astype(np.float32)
    Q[..., 0] = np.clip(Q[..., 0], 0, 100)
    return Q


def apply_li_T(T, A, m03, w):
    """apply_li on a single T channel array (n, 70, 35)."""
    T = T.copy()
    q = T[m03].astype(np.float64)
    an = q - q.mean((1, 2), keepdims=True)
    T[m03] = (q + w * (A[m03][..., 1].astype(np.float64) - an)).astype(np.float32)
    return T


def vp_factor(Q, T_rhw, kappa):
    """RH <- clip(RH * [es(T_RHw) / es(T_blend)]^kappa, 0, 100); other channels unchanged (PREREG item b)."""
    import h00 as H
    Q = Q.copy()
    T1 = Q[..., 1].astype(np.float64)
    T0 = np.asarray(T_rhw, np.float64)
    f = np.exp(kappa * (np.log(H.es(T0)) - np.log(H.es(T1))))
    Q[..., 0] = np.clip(Q[..., 0].astype(np.float64) * f, 0, 100).astype(np.float32)
    return Q


def rh_weights(W):
    """(4, M) weights with every row = the RH row."""
    W = np.asarray(W, np.float64)
    return np.tile(W[0], (W.shape[0], 1))


def passes(g):
    """PREREG pass rule on {fold: (RH+T gain, total gain)}."""
    return bool(g["V1"][0] >= PASS_V1 and g["V2"][0] >= PASS_V2 and g["VM"][1] >= PASS_VM)
