"""T25: reusable, cross-fitted blend-weight fitter (absorbs the former T22c; meant for T22d).

The final prediction at scored hour h (00, 03, ..., 21 UTC) and variable v is a convex combination of M blend members
and, at 00 UTC only, an optional 00 UTC model m:

    h != 00 :  final = sum_i w_hv,i * P_i
    h == 00 :  final = alpha_v * m + (1 - alpha_v) * sum_i w_0v,i * P_i

Every scheme is stored as coefficients C (8, 4, K) on [P_1..P_M, m] (K = M + 1 with a model, else M), each row on
the simplex (model coefficient 0 except at 00 UTC).  Because the coefficients sum to 1, the error of the final
prediction is the same combination of the members' errors, so every score is exact from per-day, per-scored-hour,
per-variable error Gram matrices (no prediction is materialized).

Schemes (scheme=...):
  "shared"       one member-weight vector for every hour and variable, chosen on a simplex grid (step 0.01 for
                 M <= 3, 0.02 for M = 4, 0.05 beyond) by maximizing the official score 1 - mean_v RMSE_v / C_v (the
                 T21 protocol); alpha_v closed-form per variable given the weights.
  "per_var"      one member-weight vector per variable (shared by the 8 hours), same grid, per-variable RMSE; alpha_v
                 closed-form given the weights.
  "per_hour_var" per (hour, variable): exact simplex QP of the member weights (at 00 UTC jointly with alpha), then
                 shrunk toward the "shared" fit: C = (1 - s) * C_hat + s * C_shared.  s is chosen by a nested
                 2-block split of the fitting days (first half / second half, both directions) on the grid
                 0, 0.1, ..., 1 unless shrink= is a number.
Options: alpha="fit" (closed form, clipped to [0, 1]), or a fixed length-4 vector (e.g. (0, 0, .5, .5) with m = the
t8_eval wind map reproduces the old 00 UTC wind fix); w_fixed=<M weights> fixes the shared member weights.

Cross-fitting: the coefficients scored on fold f are fitted on the pooled Gram matrices of the other folds (V1 <- VM,
VM <- V1), never on f's truth.

  from fitter import fold_stats, fit_blend, evaluate, day_bootstrap
  st = {f: fold_stats([ens_f, ridge_f], Y_f, t_f, h00=h00_f) for f in ("V1", "VM")}
  res = fit_blend(st, scheme="per_hour_var")        # res["folds"][f]["score"], ["coef"], ["r"]; res["fit"][f]
"""
import itertools, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np
from common import hours, C as CNORM

SCORED = np.arange(0, 24, 3)
S_GRID = np.round(np.arange(0, 1.0001, 0.1), 2)


# ---------------------------------------------------------------- statistics
def fold_stats(members, Y, t, h00=None):
    """Error Gram matrices of one fold.

    members : list of M arrays (n, H, W, 4) aligned with Y / t (validation predictions of the blend members)
    Y       : truth (n, H, W, 4);  t: time strings 'YYYYMMDDHH' (n,) giving the hour / day of every frame
    h00     : optional 00 UTC model prediction (n, H, W, 4); only its 00 UTC frames are read (others may be NaN);
              the model rows / columns of G are zero at the other hours, where its coefficient is always 0
    Returns {"G": (D, 8, 4, K, K) sums of e_i * e_j over the pixels of each day x scored hour x variable,
             "n": (D, 8) number of pixel values, "days": list of D days, "M": M, "model": bool}.
    """
    t = np.asarray(t)
    h, day = hours(t), np.array([s[:8] for s in t])
    days = sorted(set(day[h % 3 == 0]))
    M, model = len(members), h00 is not None
    K = M + model
    G = np.zeros((len(days), 8, 4, K, K))
    n = np.zeros((len(days), 8))
    for a, dd in enumerate(days):
        for b, hh in enumerate(SCORED):
            rows = np.flatnonzero((day == dd) & (h == hh))
            if not len(rows):
                continue
            y = Y[rows].astype(np.float64)
            E = [P[rows].astype(np.float64) - y for P in members]
            if model:                         # the model slot is only used (and only read) at 00 UTC
                E.append(h00[rows].astype(np.float64) - y if hh == 0 else np.zeros_like(y))
            E = np.stack([e.reshape(-1, 4) for e in E])                                  # (K, p, 4)
            G[a, b] = np.einsum("ipv,jpv->vij", E, E)
            n[a, b] = E.shape[1]
    return {"G": G, "n": n, "days": days, "M": M, "model": model}


def pool(stats_list, day_masks=None):
    """Sum the Gram matrices of several folds (optionally of a subset of days each) -> (G (8,4,K,K), N)."""
    G, N = 0.0, 0.0
    for k, s in enumerate(stats_list):
        m = np.ones(len(s["days"]), bool) if day_masks is None else day_masks[k]
        G = G + s["G"][m].sum(0)
        N = N + s["n"][m].sum()
    return G, N


# ---------------------------------------------------------------- scoring
def _mse(G, C):
    """Per-variable sum of squared errors of coefficients C (8,4,K) under Gram sums G (..., 8, 4, K, K) -> (..., 4)."""
    return np.einsum("hvi,...hvij,hvj->...v", C, G, C)


def evaluate(stats, C):
    """Official score of coefficients C on a fold: (score, r (4,) = RMSE_v / C_v, per-day SSE (D, 4), per-day n)."""
    sse = _mse(stats["G"], C)                                                             # (D, 4)
    nd = stats["n"].sum(1)
    r = np.sqrt(sse.sum(0) / nd.sum()) / CNORM
    return float(1 - r.mean()), r, sse, nd


def day_bootstrap(stats, C_new, C_ref, k=10, draws=10000, seed=0):
    """Paired day-block bootstrap of score(C_new) - score(C_ref): k days drawn without replacement per draw."""
    _, _, sa, nd = evaluate(stats, C_new)
    _, _, sb, _ = evaluate(stats, C_ref)
    return paired_day_bootstrap(sa, sb, nd, k, draws, seed)


def paired_day_bootstrap(sa, sb, nd, k=10, draws=10000, seed=0):
    """Same as day_bootstrap from per-day SSE (D, 4) of the two predictions (e.g. evaluated on different fold
    stats of the same days) and the per-day counts nd (D,)."""
    D = len(nd)
    rng = np.random.default_rng(seed)
    sel = np.argsort(rng.random((draws, D)), 1)[:, :k]
    S = np.zeros((draws, D))
    np.put_along_axis(S, sel, 1.0, 1)
    nn = S @ nd
    sc = lambda s: 1 - (np.sqrt((S @ s) / nn[:, None]) / CNORM).mean(1)
    diff = sc(sa) - sc(sb)
    q = np.percentile(diff, [2.5, 5, 50, 95, 97.5])
    return {"k_days": k, "of_days": D, "draws": draws, "mean": float(diff.mean()), "sd": float(diff.std()),
            "p2.5": float(q[0]), "p5": float(q[1]), "p50": float(q[2]), "p95": float(q[3]), "p97.5": float(q[4]),
            "P(diff>0)": float((diff > 0).mean())}


# ---------------------------------------------------------------- solvers
def simplex_grid(M, step=None):
    """All member-weight vectors on the simplex grid (member 0 takes the remainder)."""
    step = step or (0.01 if M <= 3 else 0.02 if M == 4 else 0.05)
    g = np.round(np.arange(0, 1 + 1e-9, step), 10)
    pts = [w for w in itertools.product(g, repeat=M - 1) if sum(w) <= 1 + 1e-9]
    return np.clip(np.array([[1 - sum(w)] + list(w) for w in pts]), 0, 1)


def simplex_qp(G):
    """Exact min_c c' G c on the simplex (enumeration of supports; K <= ~8)."""
    K = len(G)
    best, arg = np.inf, None
    for r in range(1, K + 1):
        for S in itertools.combinations(range(K), r):
            Gs = G[np.ix_(S, S)]
            x = np.linalg.pinv(Gs) @ np.ones(r)
            if x.sum() <= 0:
                continue
            c = x / x.sum()
            if (c < -1e-12).any():
                continue
            full = np.zeros(K)
            full[list(S)] = np.clip(c, 0, None)
            full /= full.sum()
            val = full @ G @ full
            if val < best - 1e-15:
                best, arg = val, full
    return arg


def _alpha(G0, W, M, alpha):
    """alpha (P, 4) per grid row of member weights W (P, M) at 00 UTC; G0 = Gram at 00 UTC (4, K, K)."""
    if alpha is None:
        return np.zeros((len(W), 4))
    if not isinstance(alpha, str):
        return np.broadcast_to(np.asarray(alpha, float), (len(W), 4)).copy()
    bb = np.einsum("pi,vij,pj->pv", W, G0[:, :M, :M], W)
    bm = np.einsum("pi,vi->pv", W, G0[:, :M, M])
    mm = G0[:, M, M][None]
    den = bb - 2 * bm + mm
    a = np.where(den > 0, (bb - bm) / np.where(den > 0, den, 1), 0.0)
    return np.clip(a, 0, 1)


def _coef(W, A, model):
    """Coefficients (P, 8, 4, K) from member weights W (P, M) or (P, 4, M) and alphas A (P, 4)."""
    W = np.broadcast_to(W[:, None, :], (len(W), 4, W.shape[-1])) if W.ndim == 2 else W
    P, _, M = W.shape
    Cf = np.zeros((P, 8, 4, M + model))
    Cf[:, :, :, :M] = W[:, None]
    if model:
        Cf[:, 0, :, :M] *= (1 - A)[..., None]
        Cf[:, 0, :, M] = A
    return Cf


def _fit_grid(G, N, M, model, alpha, per_var, w_fixed=None, step=None):
    W = np.asarray(w_fixed, float)[None] if w_fixed is not None else simplex_grid(M, step)
    A = _alpha(G[0], W, M, alpha if model else None)
    Cs = _coef(W, A, model)                                                               # (P, 8, 4, K)
    sse = np.einsum("phvi,hvij,phvj->pv", Cs, G, Cs)                                      # (P, 4)
    if per_var:
        k = sse.argmin(0)                                                                 # per variable
        return np.stack([Cs[k[v], :, v] for v in range(4)], 1)
    r = np.sqrt(sse / N) / CNORM
    return Cs[r.mean(1).argmin()]


def _fit_per_hour(G, M, model, alpha):
    K = M + model
    Ch = np.zeros((8, 4, K))
    for b in range(8):
        for v in range(4):
            if b == 0 and model and isinstance(alpha, str):
                Ch[b, v] = simplex_qp(G[b, v])
            elif b == 0 and model and alpha is not None:
                a = float(np.asarray(alpha, float).reshape(-1)[v] if np.ndim(alpha) else alpha)
                T = np.zeros((K, M))                                                      # e' = (1-a) e_i + a e_m
                T[:M] = (1 - a) * np.eye(M)
                T[M] = a
                Ch[b, v, :M] = (1 - a) * simplex_qp(T.T @ G[b, v] @ T)
                Ch[b, v, M] = a
            else:
                Ch[b, v, :M] = simplex_qp(G[b, v, :M, :M])
    return Ch


def fit_coef(G, N, M, model, scheme="shared", alpha="fit", w_fixed=None, shrink="nested", step=None, nested=None):
    """Fit coefficients (8, 4, K) on pooled Gram sums G (8, 4, K, K), N.  `nested` = (G_A, N_A, G_B, N_B) halves of
    the same fitting days, used to choose the per_hour_var shrinkage when shrink == "nested".  Returns (C, info)."""
    if scheme == "shared":
        return _fit_grid(G, N, M, model, alpha, False, w_fixed, step), {}
    if scheme == "per_var":
        return _fit_grid(G, N, M, model, alpha, True, None, step), {}
    assert scheme == "per_hour_var", scheme
    C0 = _fit_grid(G, N, M, model, alpha, False, w_fixed, step)
    Ch = _fit_per_hour(G, M, model, alpha)
    if shrink != "nested":
        s = float(shrink)
        return (1 - s) * Ch + s * C0, {"shrink": s}
    GA, NA, GB, NB = nested
    sc = np.zeros(len(S_GRID))
    for (Gf, Nf), (Ge, Ne) in (((GA, NA), (GB, NB)), ((GB, NB), (GA, NA))):
        c0 = _fit_grid(Gf, Nf, M, model, alpha, False, w_fixed, step)
        ch = _fit_per_hour(Gf, M, model, alpha)
        for k, s in enumerate(S_GRID):
            c = (1 - s) * ch + s * c0
            sc[k] += 1 - (np.sqrt(_mse(Ge, c) / Ne) / CNORM).mean()
    s = float(S_GRID[sc.argmax()])
    return (1 - s) * Ch + s * C0, {"shrink": s, "nested_scores": (sc / 2).round(6).tolist()}


def _halves(stats):
    D = len(stats["days"])
    a = np.arange(D) < D // 2
    return a, ~a


def _fit_on(stats_list, **kw):
    G, N = pool(stats_list)
    nested = None
    if kw.get("scheme") == "per_hour_var" and kw.get("shrink", "nested") == "nested":
        hs = [_halves(s) for s in stats_list]
        GA, NA = pool(stats_list, [h[0] for h in hs])
        GB, NB = pool(stats_list, [h[1] for h in hs])
        nested = (GA, NA, GB, NB)
    s0 = stats_list[0]
    return fit_coef(G, N, s0["M"], s0["model"], nested=nested, **kw)


# ---------------------------------------------------------------- public API
def fit_blend(folds, scheme="shared", alpha="fit", w_fixed=None, shrink="nested", step=None):
    """Fit blend weights (+ the 00 UTC alpha) and their cross-fitted score.

    folds  : {fold: stats from fold_stats(...)} or {fold: dict(members=[...], Y=..., t=..., h00=None)}
             (two or more folds; every fold must have the same members in the same order)
    scheme : "shared" | "per_var" | "per_hour_var" (see the module docstring)
    alpha  : "fit" or a fixed vector of 4 (ignored without a 00 UTC model)
    w_fixed: fixed shared member weights (length M), e.g. [0.8, 0.2]; the alphas are still fitted
    shrink : "nested" or a number in [0, 1] (per_hour_var only)
    Returns {"folds": {f: {"coef": C fitted on the other folds (8, 4, K), "score": cross-fitted official score on f,
                           "r": RMSE_v / C_v on f, "info": shrinkage info}},
             "fit": {f: coefficients fitted on fold f alone (for building candidates)},
             "fit_pooled": coefficients fitted on all folds pooled, "stats": the fold stats}
    """
    st = {f: (s if "G" in s else fold_stats(s["members"], s["Y"], s["t"], s.get("h00"))) for f, s in folds.items()}
    kw = dict(scheme=scheme, alpha=alpha, w_fixed=w_fixed, shrink=shrink, step=step)
    out = {"folds": {}, "fit": {}, "stats": st}
    for f in st:
        C, info = _fit_on([st[g] for g in st if g != f], **kw)
        s, r, _, _ = evaluate(st[f], C)
        out["folds"][f] = {"coef": C, "score": s, "r": r, "info": info}
        out["fit"][f] = _fit_on([st[f]], **kw)[0]
    out["fit_pooled"] = _fit_on(list(st.values()), **kw)[0]
    return out


def describe(C, M):
    """Readable form of coefficients: member weights of the blend per (hour, variable) and the 00 UTC alpha."""
    K = C.shape[-1]
    A = C[0, :, M] if K > M else np.zeros(4)
    W = C[:, :, :M].copy()
    W[0] = W[0] / np.maximum(1 - A, 1e-12)[:, None]
    return {"blend_w_hour_var_member": W.round(3).tolist(), "alpha00_RH_T_U_V": A.round(3).tolist()}
