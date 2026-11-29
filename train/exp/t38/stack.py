"""T38: hour-local grouped ridge STACKER on out-of-fold U-Net + zoo8 predictions (Fable lever 4, T28 report).

Style of train/exp/t29/zoo.py: every WRF pixel belongs to the group of its nearest GFS cell (h00.nearest_cells, the
same 40 groups as the zoo); the pixels of a group share one set of coefficients, and there is a separate fit for every
scored hour h (00, 03, ..., 21 UTC) over the scored training hours with Gaussian hour weights exp(-0.5 (dh / sig)^2)
(dh = circular hour distance; sig = 0 means hour h only; rows below 1e-4 of the maximum weight dropped).

Per pixel and frame, with U = U-Net prediction, Z = zoo8, G = interpolated GFS (4 variables each):
  anchor   B = 0.60 U + 0.40 Z                                    (the fixed C15a-style blend)
  features f = [U - G, Z - G, G]  (12; the same span as [U, Z, G], better conditioned)
  target   r = Y - B  (all 4 variables at once, shared design)
  fit      weighted standardisation of f (weighted mean / sd + 1e-6), ridge  (Gm + lam I) beta = q  on the
           standardised weighted Gram (per unit weight), so lam = 0 is OLS and lam -> inf returns the anchor:
           the penalty pulls the stacker toward the fixed 0.60 / 0.40 blend (beta = 0)
  output   B + c + ((f - mu) / sd) @ beta, RH clipped to [0, 100];  c = weighted mean residual of the group-hour
           ("free" intercept) or 0 ("none": no level shift learned from the training period)
Variants (chosen by the inner block CV, never on a held-out month): groups "cell" (one design per GFS-cell group,
as the zoo) or "pool" (one design shared by the whole domain, per scored hour); features "all" (the 12 for every
output variable) or "own" (variable v only uses U_v - G_v, Z_v - G_v, G_v).
Everything is solved from per (group, scored hour, date block) sufficient statistics, so the inner block
cross-validation that picks the variant is exact and cheap.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "t25"), os.path.join(HERE, "..", "..")]
import numpy as np
from common import C as CNORM
from h00 import nearest_cells

WU = 0.60
SCORED = np.arange(0, 24, 3)
NF = 12


def group_ids(d):
    gi, gj = nearest_cells(d)
    PI, PJ = np.meshgrid(gi, gj, indexing="ij")
    return (PI * 13 + PJ).ravel()


def anchor(U, Z):
    return WU * U + (1 - WU) * Z


def feats(U, Z, G):
    """(n, P, 4) x 3 -> (n, P, 12) float64."""
    return np.concatenate([U - G, Z - G, G], -1).astype(np.float64)


def hour_index(t):
    h = np.array([int(s[-2:]) for s in t])
    assert (h % 3 == 0).all(), "scored hours only"
    return h // 3


def suff_stats(F, R, hb, blk, gid, K):
    """Sums per (group, scored hour, block): n, s_f (12), s_ff (12, 12), s_fr (12, 4), s_r (4)."""
    groups = np.unique(gid)
    ng = len(groups)
    S = {"n": np.zeros((ng, 8, K)), "f": np.zeros((ng, 8, K, NF)), "ff": np.zeros((ng, 8, K, NF, NF)),
         "fr": np.zeros((ng, 8, K, NF, 4)), "r": np.zeros((ng, 8, K, 4)), "groups": groups}
    for gk, g in enumerate(groups):
        pix = np.flatnonzero(gid == g)
        for b in range(8):
            for k in range(K):
                rows = np.flatnonzero((hb == b) & (blk == k))
                if not len(rows):
                    continue
                f = F[np.ix_(rows, pix)].reshape(-1, NF)
                r = R[np.ix_(rows, pix)].reshape(-1, 4).astype(np.float64)
                S["n"][gk, b, k] = len(f)
                S["f"][gk, b, k] = f.sum(0)
                S["ff"][gk, b, k] = f.T @ f
                S["fr"][gk, b, k] = f.T @ r
                S["r"][gk, b, k] = r.sum(0)
    return S


def hour_weights(sig):
    """(8, 8) weight of source scored hour b' for target hour b."""
    dh = np.abs(SCORED[:, None] - SCORED[None])
    dh = np.minimum(dh, 24 - dh).astype(float)
    W = (dh == 0).astype(float) if sig == 0 else np.exp(-0.5 * (dh / sig) ** 2)
    W[W < 1e-4] = 0
    return W


def pool_groups(S):
    """The same stats summed over all groups: one shared design for the whole domain (predict with pooled_gid)."""
    out = {k: S[k].sum(0, keepdims=True) for k in ("n", "f", "ff", "fr", "r")}
    out["groups"] = np.array([0])
    return out


def pooled_gid(gid):
    return np.zeros_like(gid)


def solve(S, sig, lam, blocks=None, feat="all"):
    """Coefficients from the stats of the given blocks (default all): dict mu, sd (ng, 8, 12), beta (ng, 8, 12, 4),
    rbar (ng, 8, 4).  feat="own": variable v only uses its own three features U_v - G_v, Z_v - G_v, G_v."""
    K = S["n"].shape[2]
    m = np.zeros(K)
    m[list(range(K)) if blocks is None else list(blocks)] = 1
    W = hour_weights(sig)
    agg = {k: np.einsum("ab,gbk,gbk...->ga...", W, np.broadcast_to(m, S["n"].shape), S[k])
           for k in ("n", "f", "ff", "fr", "r")}
    n = agg["n"]
    mu = agg["f"] / n[..., None]
    rbar = agg["r"] / n[..., None]
    cov = agg["ff"] / n[..., None, None] - mu[..., :, None] * mu[..., None, :]
    sd = np.sqrt(np.maximum(np.einsum("gaii->gai", cov), 0)) + 1e-6
    Gm = cov / sd[..., :, None] / sd[..., None, :]
    q = (agg["fr"] / n[..., None, None] - mu[..., :, None] * rbar[..., None, :]) / sd[..., :, None]
    if feat == "all":
        beta = np.linalg.solve(Gm + lam * np.eye(NF), q)
    else:
        assert feat == "own", feat
        beta = np.zeros_like(q)
        for v in range(4):
            ix = [v, 4 + v, 8 + v]
            beta[..., ix, v] = np.linalg.solve(Gm[..., ix, :][..., :, ix] + lam * np.eye(3), q[..., ix, v][..., None])[..., 0]
    return {"mu": mu, "sd": sd, "beta": beta, "rbar": rbar, "groups": S["groups"], "sig": sig, "lam": lam}


def predict(coef, U, Z, G, hb, gid, intercept="free", rows=None):
    """Stacked prediction (n, P, 4) float32 for frames with scored-hour index hb."""
    rows = np.arange(len(U)) if rows is None else rows
    out = np.empty((len(rows), U.shape[1], 4), np.float32)
    for gk, g in enumerate(coef["groups"]):
        pix = np.flatnonzero(gid == g)
        for b in range(8):
            rr = rows[hb[rows] == b]
            if not len(rr):
                continue
            u, z, gg = U[np.ix_(rr, pix)], Z[np.ix_(rr, pix)], G[np.ix_(rr, pix)]
            f = feats(u, z, gg)
            y = anchor(u, z).astype(np.float64) + ((f - coef["mu"][gk, b]) / coef["sd"][gk, b]) @ coef["beta"][gk, b]
            if intercept == "free":
                y = y + coef["rbar"][gk, b]
            out[np.ix_(np.flatnonzero(hb[rows] == b), pix)] = y
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    return out


def score_sse(sse, n):
    """Official score from per-variable SSE (4,) and the count of pixel values n."""
    return float(1 - (np.sqrt(sse / n) / CNORM).mean())


def fit_config(Sc, Sp, gid, cfg, blocks=None):
    """(coef, gid to predict with) for a config dict with sig, lam, groups ("cell" | "pool"), feat ("all" | "own")."""
    S = Sc if cfg["groups"] == "cell" else Sp
    g = gid if cfg["groups"] == "cell" else pooled_gid(gid)
    return solve(S, cfg["sig"], cfg["lam"], blocks, cfg["feat"]), g


def inner_cv(Sc, U, Z, G, Y, hb, blk, gid, grid):
    """Block CV over the context's out-of-fold rows: for each config (dict: sig, lam, intercept, groups, feat), fit on
    K-1 blocks, predict the K-th; pooled official score.  Also the anchor alone and anchor + intercept only."""
    K = Sc["n"].shape[2]
    Sp = pool_groups(Sc)
    res = []
    base = {"anchor": np.zeros(4)}
    n = 0
    for k in range(K):
        rows = np.flatnonzero(blk == k)
        n += rows.size * U.shape[1]
        A = anchor(U[rows], Z[rows])
        A[..., 0] = np.clip(A[..., 0], 0, 100)
        base["anchor"] += ((A.astype(np.float64) - Y[rows]) ** 2).sum((0, 1))
    for grp in ("cell", "pool"):
        for k in range(K):
            rows = np.flatnonzero(blk == k)
            c, g = fit_config(Sc, Sp, gid, {"sig": 0, "lam": 1e12, "groups": grp, "feat": "all"},
                              [j for j in range(K) if j != k])
            P = predict(c, U, Z, G, hb, g, "free", rows)
            base.setdefault(f"anchor+intercept|{grp}", np.zeros(4))
            base[f"anchor+intercept|{grp}"] += ((P.astype(np.float64) - Y[rows]) ** 2).sum((0, 1))
    for cfg in grid:
        sse = np.zeros(4)
        for k in range(K):
            rows = np.flatnonzero(blk == k)
            c, g = fit_config(Sc, Sp, gid, cfg, [j for j in range(K) if j != k])
            P = predict(c, U, Z, G, hb, g, cfg["intercept"], rows)
            sse += ((P.astype(np.float64) - Y[rows]) ** 2).sum((0, 1))
        res.append({**cfg, "score": score_sse(sse, n), "r": (np.sqrt(sse / n) / CNORM).round(5).tolist()})
    return res, {k: score_sse(v, n) for k, v in base.items()}
