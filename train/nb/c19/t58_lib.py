"""T58 shared code (odd/tasks/model-iteration.md T58, S29, S30; pre-registration in train/exp/t58/PREREG.md).

The rollout member R of T54 (a) gets its own slot in the per-variable blend of the C18a analog.
  members  : [ens, Da, zoo5, LGBr, R] (+ the 00 UTC model at 00 UTC)
  C18a     : W_v = [0.5 e_v, 0.5 e_v, z_v, l_v, 0] with the C17b weights (e, z, l) and the C17b alphas
  C18r     : for each group g (RH_T, U_V) with weight w_g: W_v = [(1 - w_g) * C18a_v, w_g]
  w_g      : on GRID, chosen leave-one-block-out over the 12 five-day blocks of V1 + VM (pooled objective of the group:
             mean over its variables of sqrt(sum SSE_v / sum n) / C_v; ties -> the smaller weight)
  rule     : L94 on the LOBO prediction vs the C18a analog (t54_lib.l94)

`ar_member` is the T54 (a) rollout block of train/exp/t54/t54_val.py turned into a function (same steps, same
arguments), so that the validation folds and the test period (fold "full") run the same code.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t29"), os.path.join(HERE, "..", "t25"),
           os.path.join(HERE, "..", "t50")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from common import C as CNORM  # noqa: E402
import t54_lib as A  # noqa: E402  (byte copy of train/exp/t54/t54_lib.py)

GROUPS = {"RH_T": (0, 1), "U_V": (2, 3)}
GRID = (0.10, 0.15, 0.20)
NAMES = ["ens", "Da", "zoo5", "LGBr", "R"]
# C17b per-variable weights on [U-Net slot, zoo5, LGBr] (t50_lib.W17) -> C18a weights on [ens, Da, zoo5, LGBr, R]
W17 = np.array([[0.55, 0.45, 0.0], [0.40, 0.45, 0.15], [0.55, 0.30, 0.15], [0.55, 0.35, 0.10]])
W18 = np.c_[0.5 * W17[:, :1], 0.5 * W17[:, :1], W17[:, 1:], np.zeros(4)]


def weights(w):
    """(4, 5) member weights for group weights w = {group: w_g} (missing group -> 0, i.e. C18a)."""
    W = W18.copy()
    for g, vs in GROUPS.items():
        x = float(w.get(g, 0.0))
        for v in vs:
            W[v] = (1 - x) * W18[v]
            W[v, 4] = x
    assert np.allclose(W.sum(1), 1)
    return W


def coef(W, alpha):
    """(8, 4, M + 1) coefficients on [members..., h00] (the fitter / assemble_coef layout)."""
    W, alpha = np.asarray(W, float), np.asarray(alpha, float)
    Cf = np.zeros((8, 4, W.shape[1] + 1))
    Cf[:, :, :-1] = W[None]
    Cf[0, :, :-1] *= (1 - alpha)[:, None]
    Cf[0, :, -1] = alpha
    return Cf


def day_sse(G, Cf):
    """Per-day SSE (D, 4) from the fold Gram matrices G (D, 8, 4, K, K) and coefficients Cf (8, 4, K)."""
    return np.einsum("hvi,dhvij,hvj->dv", Cf, G, Cf)


def group_obj(sse, n, g):
    """Pooled objective of group g: mean over its variables of sqrt(sum SSE_v / sum n) / C_v."""
    vs = list(GROUPS[g])
    return float((np.sqrt(sse[vs] / n) / CNORM[vs]).mean())


def choose(parts, alpha, grid=GRID):
    """w_g per group on `grid` from pooled (G, n) parts; ties -> the smaller weight.  Returns ({g: w}, {g: curve})."""
    n = sum(float(p[1].sum()) for p in parts)
    curves = {g: [] for g in GROUPS}
    for x in grid:
        Cf = coef(weights({g: x for g in GROUPS}), alpha)
        sse = sum(day_sse(G, Cf).sum(0) for G, _ in parts)
        for g in GROUPS:
            curves[g].append(group_obj(sse, n, g))
    out = {}
    for g, c in curves.items():
        c = np.array(c)
        out[g] = float(grid[int(np.flatnonzero(c <= c.min() + 1e-15)[0])])
    return out, {g: [round(x, 7) for x in c] for g, c in curves.items()}


def ar_member(ctx, d, Xg, fold, h00_model, li, H):
    """T54 (a) rollout for `fold` (V1 / VM: validation rows; full: test rows).  Steps as train/exp/t54/t54_val.py:
    basis on the fold's training WRF, lambda by rolling out the last INNER_DAYS training days (fit on the earlier days,
    initial state from a 00 UTC model fitted on the earlier days), refit on all training transitions, rollout of the
    prediction rows from the projection of `h00_model` at 00 UTC.  Returns (basis, {time: z}, info)."""
    ntr = ctx.ntr
    tri, pri = ctx.rows(fold)
    B = A.Basis(ctx.Yf[tri])
    gz = B.z(ctx.G, A.K_GFS)
    zf = np.full((ntr, 4 * A.K_STATE), np.nan)
    zf[tri] = B.z(ctx.Yf[tri])
    day_tr = A.day_of(ctx.t[tri])
    inner = sorted(set(day_tr))[-A.INNER_DAYS:]
    mi = np.isin(day_tr, inner)
    tra, trb = tri[~mi], tri[mi]
    pa = A.transitions(ctx.t, ctx.hh, tra)
    Xa = A.ar_design(zf[pa[:, 0]], gz, li, pa[:, 1], ctx.hh)
    dza = zf[pa[:, 1]] - zf[pa[:, 0]]
    mdl_a = H.fit_h00(d, Xg, tra[ctx.hh[tra] == 0], lam=0.01, rh_phys=False)
    r0b = trb[ctx.hh[trb] == 0]
    z0b = dict(zip(A.day_of(ctx.t[r0b]), B.z(H.predict_h00(mdl_a, d["Xtr"][r0b], Xg[r0b]).reshape(-1, 2450, 4))))
    scb = trb[np.isin(ctx.hh[trb], A.SCORED[1:])]
    inner_sse = {}
    for lam in A.LAM_GRID:
        m = A.fit_ar(Xa, dza, lam)
        out, _, _ = A.rollout(m, ctx.t, ctx.hh, trb, z0b, gz, li)
        inner_sse[lam] = float(sum(((out[ctx.t[r]] - zf[r]) ** 2).sum() for r in scb if ctx.t[r] in out))
    pers = float(sum(((z0b[ctx.t[r][:8]] - zf[r]) ** 2).sum() for r in scb if ctx.t[r][:8] in z0b))
    lam = min(inner_sse, key=inner_sse.get)
    pr = A.transitions(ctx.t, ctx.hh, tri)
    m = A.fit_ar(A.ar_design(zf[pr[:, 0]], gz, li, pr[:, 1], ctx.hh), zf[pr[:, 1]] - zf[pr[:, 0]], lam)
    r0 = pri[ctx.hh[pri] == 0]
    G0 = ctx.G[r0].reshape(-1, 70, 35, 4)                       # = Xg[r0] for training rows
    z0 = dict(zip(A.day_of(ctx.t[r0]), B.z(H.predict_h00(h00_model, ctx.X[r0], G0).reshape(-1, 2450, 4))))
    out, miss, no0 = A.rollout(m, ctx.t, ctx.hh, pri, z0, gz, li)
    info = {"lam": lam, "inner_zspace_sse": inner_sse, "inner_persistence_sse": pers, "n_transitions": int(len(pr)),
            "n_inner_fit_transitions": int(len(pa)), "inner_days": inner,
            "basis_explained_var": [round(x, 4) for x in B.evr], "missing_hours_in_rollout": miss,
            "days_without_00": no0}
    return B, out, info


def ar_fields(B, out, tv, fill):
    """R on the rows tv (time strings): back-projected rollout; rows without a rollout state take `fill` (zoo5).
    Returns (P float32 (n, 70, 35, 4), RH not clipped; number of filled rows)."""
    have = np.array([k in out for k in tv])
    Z = np.stack([out[k] if k in out else np.zeros(4 * A.K_STATE) for k in tv])
    P = B.back(Z).reshape(-1, 70, 35, 4)
    P[~have] = fill[~have]
    return P, int((~have).sum())
