"""T66 shared code (odd/tasks/model-iteration.md T66, S32; pre-registration in train/exp/t66/PREREG.md).

member66 = train/exp/t43/zoo43.member43 mode a1 (hour-local members) or train/exp/t29/zoo.member (GLtau30, sig None)
with an extra per-row training weight e(t) for several weight variants in one pass (the design matrix is built once per
group).  With e = 1 ("base") it is the C19 zoo5 a1 member exactly (same weights, same arithmetic order).
Only the scored hours 03..21 UTC are predicted; the other rows are NaN; RH clipped to [0, 100] as zoo / zoo43.
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t29")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

ONSET = "2024052600"                                   # dry onset (L94)
ORIGIN = pd.Timestamp("2024-02-18")                   # zoo.Context.tsd origin
ONSET_D = (pd.Timestamp("2024-05-26") - ORIGIN).total_seconds() / 86400.
SPECS = {"base": None, "w3": ("mult", 3.0), "w10": ("mult", 10.0), "tau10": ("tau", 10.0), "tau20": ("tau", 20.0)}
DRY = ("w3", "w10", "tau10", "tau20")
ORDER = ["add_w3", "add_tau20", "add_w10", "add_tau10", "rep_w3", "rep_tau20", "rep_w10", "rep_tau10"]
VETO = -0.0005
NON0 = tuple(range(3, 24, 3))
Z5 = ["HLc5", "HLd_tau30", "HLg_lag6", "GLtau30", "HLf_lag0"]


def dry_weight(ctx, tri, spec):
    """Extra training weight e(t) on rows tri (PREREG table)."""
    if spec is None:
        return np.ones(len(tri))
    kind, x = spec
    dry = ctx.t[tri] >= ONSET
    assert np.array_equal(dry, ctx.tsd[tri] >= ONSET_D - 1e-9)
    if kind == "mult":
        return np.where(dry, x, 1.0)
    assert kind == "tau"
    return np.where(dry, 1.0, np.exp(-np.maximum(0.0, ONSET_D - ctx.tsd[tri]) / x))


def member66(ctx, tri, pri, names, lags=(-2, -1, 0, 1, 2), ns=3, sig=None, tau=None, lam=0.03):
    """{name: (len(pri), 70, 35, 4) float32}, NaN outside 03..21 UTC, RH clipped; names from SPECS."""
    assert tri.max() < ctx.ntr, "fit rows must be training rows"
    li = ctx.lag_rows(lags)
    rec = np.ones(len(tri)) if tau is None else np.exp(-(ctx.tsd[tri].max() - ctx.tsd[tri]) / tau)
    E = {k: dry_weight(ctx, tri, SPECS[k]) for k in names}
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
                w = w0 if SPECS[k] is None else w0 * E[k]
                sel = w > 1e-4 * w.max()
                ww, At, Rt = w[sel], Atr[sel], Rt_all[sel]
                sw = ww.sum()
                mu = (ww[:, None] * At).sum(0) / sw
                sd = np.sqrt((ww[:, None] * (At - mu) ** 2).sum(0) / sw) + 1e-6
                Zs = (At - mu) / sd
                rm = (ww[:, None] * Rt).sum(0) / sw
                Zw = Zs * ww[:, None]
                cf = np.linalg.solve(Zw.T @ Zs + lam * sw * np.eye(Zs.shape[1]), Zw.T @ (Rt - rm))
                P[k][np.ix_(ip, pix)] += (((Ap - mu) / sd) @ cf + rm).reshape(len(ip), len(pix), 4)
        done |= np.isin(hpr, NON0)
    out = {}
    for k in names:
        Q = P[k].reshape(len(pri), 70, 35, 4)
        Q[~done] = np.nan
        Q[..., 0] = np.clip(Q[..., 0], 0, 100)
        out[k] = Q
    return out


def clip_rh(P):
    P = P.copy()
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def mean_members(Ps):
    """RH-clipped mean of RH-clipped members (t62_val.mean_members)."""
    return clip_rh(sum(clip_rh(P).astype(np.float32) for P in Ps) / np.float32(len(Ps)))


def config_zoo(cfg, base_members, dry_members, m03, zoo_base):
    """Zoo slot of a configuration on scored rows: base_members / dry_members = 5 arrays each (scored rows, RH clipped,
    valid at m03); zoo_base = the C19 zoo (all scored rows).  00 UTC rows stay zoo_base."""
    use, x = cfg.split("_")
    D = mean_members([P[m03] for P in dry_members[x]])
    Z = zoo_base.copy()
    if use == "add":
        Z[m03] = mean_members([P[m03] for P in base_members] + [D])
    else:
        assert use == "rep"
        Z[m03] = D
    return Z


def choose(gains_v2, gains_v1):
    """PREREG choice rule -> (config, info)."""
    ok = [c for c in ORDER if gains_v1[c] >= VETO]
    pool, flag = (ok, "") if ok else (list(ORDER), "vetoed by V1")
    best = max(gains_v2[c] for c in pool)
    pick = next(c for c in pool if gains_v2[c] >= best - 1e-6)
    if not flag and gains_v2[pick] <= 0:
        flag = "no V2 gain (built anyway, S32 not gating)"
    return pick, {"vetoed": [c for c in ORDER if c not in ok], "flag": flag, "V2_gain": gains_v2[pick],
                  "V1_gain": gains_v1[pick]}
