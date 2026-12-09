"""T76 shared code (odd/tasks/model-iteration.md T76, S37; rules in train/exp/t76/PREREG.md).

Per-variable simplex weights over [ens, Da, D, zoo, LGBr, R] with a ridge prior toward the C20d weights, the 00 UTC
model fixed (alpha), and the U/V distance gate generalised to the net slot N = {ens, Da, D}.
Exact SSE from per-day Gram matrices; exact convex solve by support enumeration (no gate), SLSQP for the gated U/V.
"""
import itertools
import numpy as np

NAMES = ["ens", "Da", "D", "zoo", "LGBr", "R"]
NET = (0, 1, 2)
ZOO = 3
GATE_VARS = (2, 3)
KAPPA, D0 = 0.12, 1.5
# C20d weights (t62_val.weights19(W_R19) on [ens, Da, zoo, LGBr, R]) with D = 0 inserted
W0 = np.array([[0.23375, 0.23375, 0.0, 0.3825, 0.0, 0.15],
               [0.17, 0.17, 0.0, 0.3825, 0.1275, 0.15],
               [0.275, 0.275, 0.0, 0.30, 0.15, 0.0],
               [0.2475, 0.2475, 0.0, 0.315, 0.09, 0.10]])
LAMBDAS = [0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, np.inf]


def w19_to_w0(W19):
    """(4, 5) C19 weights on [ens, Da, zoo, LGBr, R] -> (4, 6) with D = 0."""
    return np.c_[W19[:, :2], np.zeros(4), W19[:, 2:]]


def eff_weights(w, s):
    """Gated weights for one day: s (already min(delta, w_N)) moved from the net members (in proportion) to the zoo."""
    w = np.asarray(w, np.float64)
    wn = w[list(NET)].sum()
    if s <= 0 or wn <= 0:
        return w.copy()
    e = w.copy()
    e[list(NET)] -= s * w[list(NET)] / wn
    e[ZOO] += s
    return e


def day_shift(w, delta):
    """s_k = min(delta_k, w_N) (0 if w_N = 0)."""
    wn = float(np.asarray(w)[list(NET)].sum())
    return np.minimum(delta, wn) if wn > 0 else np.zeros_like(delta)


def grams(Ps, H0, Y, t_hours, day_rows, alpha):
    """Per-day, per-variable Gram (D, 4, 7, 7) float64 of [P_0..P_5, target]: non-00 rows target Y; 00 UTC rows use
    columns (1 - alpha) P_i and target Y - alpha H0, so SSE_k(w) = [w; -1]' G_k [w; -1] exactly."""
    M = len(Ps)
    D = len(day_rows)
    G = np.zeros((D, 4, M + 1, M + 1))
    for k, rows in enumerate(day_rows):
        h0 = t_hours[rows] == 0
        for v in range(4):
            a = float(alpha[v])
            for sel, scale, tgt in ((rows[~h0], 1.0, None), (rows[h0], 1.0 - a, a)):
                if len(sel) == 0:
                    continue
                cols = [Ps[i][sel][..., v].astype(np.float64).ravel() * scale for i in range(M)]
                y = Y[sel][..., v].astype(np.float64).ravel()
                if tgt is not None:
                    y = y - tgt * H0[sel][..., v].astype(np.float64).ravel()
                A = np.stack(cols + [y], 1)
                G[k, v] += A.T @ A
    return G


def sse_days(Gv, w, delta=None):
    """Per-day SSE (D,) of variable v for weights w; delta (D,) per-day gate delta (None = no gate)."""
    D = len(Gv)
    out = np.zeros(D)
    if delta is None:
        q = np.r_[w, -1.0]
        return np.einsum("i,kij,j->k", q, Gv, q)
    s = day_shift(w, delta)
    for k in range(D):
        q = np.r_[eff_weights(w, s[k]), -1.0]
        out[k] = q @ Gv[k] @ q
    return out


def _convex_min(A, b):
    """min w'Aw - 2b'w on the simplex: enumeration of supports with the KKT bordered system (A PSD)."""
    M = len(b)
    best, arg = np.inf, None
    for r in range(1, M + 1):
        for S in itertools.combinations(range(M), r):
            S = list(S)
            K = np.zeros((r + 1, r + 1))
            K[:r, :r] = 2 * A[np.ix_(S, S)]
            K[:r, r] = 1.0
            K[r, :r] = 1.0
            rhs = np.r_[2 * b[S], 1.0]
            x = np.linalg.lstsq(K, rhs, rcond=None)[0][:r]
            if (x < -1e-12).any() or abs(x.sum() - 1) > 1e-9:
                continue
            w = np.zeros(M)
            w[S] = np.clip(x, 0, None)
            w /= w.sum()
            val = w @ A @ w - 2 * b @ w
            if val < best - 1e-15:
                best, arg = val, w
    return arg


def _slsqp(J, start, M):
    from scipy.optimize import minimize
    r = minimize(J, start, method="SLSQP", bounds=[(0, 1)] * M,
                 constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                 options={"ftol": 1e-14, "maxiter": 1000})
    w = np.clip(r.x, 0, None)
    return w / w.sum()


def fit(Gv, w0, lam, delta=None, check=False):
    """Weights minimising J(w) = SSE(w)/SSE(w0) + lam ||w - w0||^2 on the simplex over the days of Gv (D, 7, 7).
    delta None -> exact convex solve; else SLSQP (3 starts) on the exact gated objective.  Returns (w, info).
    check: for the exact solve, also report J of an SLSQP run from w0 (must not beat the exact minimum)."""
    from scipy.optimize import minimize
    w0 = np.asarray(w0, np.float64)
    M = len(w0)
    if np.isinf(lam):
        return w0.copy(), {"how": "prior"}
    s0 = sse_days(Gv, w0, delta).sum()
    Gs = Gv.sum(0)
    A = Gs[:M, :M] / s0 + lam * np.eye(M)
    b = Gs[:M, M] / s0 + lam * w0
    wq = _convex_min(A, b)

    def J(w):
        return sse_days(Gv, w, delta).sum() / s0 + lam * float(((w - w0) ** 2).sum())
    if delta is None or not np.any(delta > 0):
        info = {"how": "exact", "J": J(wq), "J_prior": J(w0)}
        if check:
            info["J_slsqp_from_w0"] = J(_slsqp(J, w0, M))
            assert info["J"] <= info["J_slsqp_from_w0"] + 1e-9, info
        return wq, info
    cands = [w0, wq, np.full(M, 1.0 / M)]
    outs = list(cands)
    for st in cands:
        outs.append(_slsqp(J, st, M))
    vals = [J(w) for w in outs]
    k = int(np.argmin(vals))
    return outs[k], {"how": "slsqp", "J": vals[k], "J_prior": J(w0), "J_nogate_exact": J(wq), "pick": k}


def choose_lam(curve):
    """curve: list of (lam, held-out r) in LAMBDAS order -> lam with the lowest r; ties (1e-12 rel) -> larger lam."""
    best = min(r for _, r in curve)
    ok = [l for l, r in curve if r <= best * (1 + 1e-12)]
    return max(ok)


def materialize6(Ps, H0, W, alpha, hrs):
    """Blend with per-variable weights W (4, 6) at every scored hour; at 00 UTC alpha H0 + (1 - alpha) B (float32)."""
    W = np.asarray(W, np.float32)
    B = sum(Ps[i] * W[:, i] for i in range(len(Ps)) if np.any(W[:, i]))
    m0 = hrs == 0
    a = np.asarray(alpha, np.float32)
    Q = B.copy()
    Q[m0] = a * H0[m0] + (1 - a) * B[m0]
    return Q


def gate6(Q, Ps, W, alpha, hrs, delta_row):
    """Generalised U/V gate (direct path): Q[..., v] += s (zoo - net slot_v), s = min(delta, w_N), x (1 - alpha) at 00."""
    Q = Q.copy()
    h0 = hrs == 0
    for v in GATE_VARS:
        wn = float(np.sum(W[v, list(NET)]))
        if wn <= 0:
            continue
        slot = sum(Ps[i][..., v].astype(np.float64) * (W[v, i] / wn) for i in NET if W[v, i] > 0).astype(np.float32)
        s = np.minimum(delta_row, wn)
        s = np.where(h0, s * (1 - alpha[v]), s).astype(np.float32)
        Q[..., v] += s[:, None, None] * (Ps[ZOO][..., v] - slot)
    return Q
