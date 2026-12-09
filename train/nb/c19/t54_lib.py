"""T54 shared code (odd/tasks/model-iteration.md T54, S29): three Kaggle-CPU kill tests / diagnostics from L97.

Runs only inside private Kaggle CPU kernels (train/exp/t54/kaggle_t54.sh); this PC only edits and pushes (S25).

(a) Linear autoregressive rollout in WRF PC space (StormCast-like kill test).
    Basis   : per variable, pixel-centred PCA of the fold's raw training WRF fields (all hours; t12_pca "raw|pixel"),
              top K_STATE = 75 components; coordinates divided by the metric constant C_v.
    State   : z_h (4 x 75 = 300).  GFS features: the interpolated GFS field (common.gfs_to_wrf) projected on the
              top K_GFS = 25 WRF components of each variable (same centre, / C_v) at lags h-1, h, h+1 (300);
              static = intercept + hour-of-day one-hot (h = 1..23).
    Model   : z_h = z_{h-1} + ridge([z_{h-1}, g_{h-1}, g_h, g_{h+1}, onehot_h])  (target = increment, so the penalty
              shrinks toward persistence), teacher-forced on same-day training transitions (h-1 -> h, h >= 1; the
              23 -> 00 UTC restart is never a transition).  Features standardised, unpenalised intercept,
              penalty lam * n * I, float64 solve.
    lam     : chosen on LAM_GRID by rolling out the last INNER_DAYS training days of the fold (fit on the earlier
              days, initial state = a 00 UTC model fitted on the earlier days), z-space SSE at 03-21 UTC; then refit
              on all training transitions of the fold.
    Rollout : each validation day starts from the projection of the fold's 00 UTC model (T25 h00) at 00 UTC and
              steps hourly to 23 UTC; the member's scored-hour prediction = mu + back-projection (00 UTC = projected
              00 UTC model).
    Use     : added to zoo5 as a 6th equal member (weight 1/6 inside the zoo slot) of the C17b analog.
    Kill    : blend gain on V1 < KILL_GAIN_A, or day-to-day error correlation with the C17b analog >= KILL_CORR_A
              (correlation of the daily-mean normalised error fields (P - Y) / C_v over day x pixel x variable).
(b) Distance-gated ens / zoo weight.
    d_g(day): Mahalanobis distance of the day's domain-mean GFS (daily mean over the WRF domain of the interpolated
              GFS) in the group's two variables -- RH_T = (T, RH), U_V = (U, V) -- from the cloud of the fold's
              training days (mean and covariance of the training days, i.e. in training standard deviations).
    Kill    : r_g = corr over a fold's days of (r_ens - r_zoo5) (per-day RMSE / C_v, mean over the group's variables)
              and d_g; group g kept only if |r_g| >= KILL_R_B on V1 AND VM with the same sign.
    Gate    : per day, w_ens,v = w0_ens,v - kappa_g * max(0, d_g - D0), w_zoo,v takes the difference (ens + zoo weight
              constant, LGBr weight and 00 UTC alphas unchanged, w_ens clipped to [0, w0_ens + w0_zoo]); D0 = 1.5
              pre-registered; kappa_g on KAPPA_GRID, fitted leave-one-block-out over the 12 five-day blocks of V1 + VM
              (objective: mean over the group's variables of RMSE_v / C_v of the fitting days).
(c) Learning curve (diagnostic): zoo5 refitted on the last 25 / 50 / 75 / 100 % of the V1 training days, scored on V1,
    r_v(N) = A_v + B_v / N per variable (least squares on the 4 points), gain of N -> 1.25 N.

Decision rule for (a) and (b) (L94): V1 gain >= +0.0015, V1 paired day-bootstrap p5 > 0, >= 5 of the 6 V1 five-day
blocks positive, and VM gain not below -0.0015 (VM is only a veto).
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t29"), os.path.join(HERE, "..", "t25"),
           os.path.join(HERE, "..", "t50")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from common import C as CNORM  # noqa: E402

SCORED = tuple(range(0, 24, 3))
# (a)
K_STATE, K_GFS = 75, 25
AR_LAGS = (-1, 0, 1)
LAM_GRID = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
INNER_DAYS = 14
KILL_GAIN_A, KILL_CORR_A = 0.0005, 0.92
# (b)
GROUPS = {"RH_T": (0, 1), "U_V": (2, 3)}
KILL_R_B = 0.2
D0 = 1.5
KAPPA_GRID = np.round(np.arange(-0.30, 0.30001, 0.01), 2)
# (c)
FRACS = (0.25, 0.5, 0.75, 1.0)
EXTRA = 1.25
# L94
L94_GAIN, L94_P5, L94_BLOCKS, L94_VETO = 0.0015, 0.0, 5, -0.0015


def day_of(t):
    return np.array([s[:8] for s in t])


# ---------------------------------------------------------------- (a) PCA basis and AR rollout
class Basis:
    """Per-variable pixel-centred PCA of training WRF fields Yf (n, 2450, 4); coordinates / C_v."""

    def __init__(self, Yf):
        self.mu = Yf.mean(0, dtype=np.float64)                                   # (2450, 4)
        self.V = []
        self.evr = []
        for v in range(4):
            a = Yf[..., v].astype(np.float64) - self.mu[:, v]
            w, U = np.linalg.eigh(a.T @ a)
            self.V.append(U[:, ::-1][:, :K_STATE].copy())
            w = w[::-1]
            self.evr.append(float(w[:K_STATE].sum() / w.sum()))

    def z(self, F, k=K_STATE):
        """(n, 2450, 4) -> (n, 4k)."""
        return np.concatenate([(F[..., v].astype(np.float64) - self.mu[:, v]) @ self.V[v][:, :k] / CNORM[v]
                               for v in range(4)], 1)

    def back(self, z):
        """(n, 4 K_STATE) -> (n, 2450, 4) float32."""
        n = len(z)
        out = np.empty((n, 2450, 4))
        for v in range(4):
            out[..., v] = self.mu[:, v] + (z[:, v * K_STATE:(v + 1) * K_STATE] * CNORM[v]) @ self.V[v].T
        return out.astype(np.float32)


def transitions(t, hh, rows):
    """(prev, cur) row pairs among `rows` with cur hour h >= 1 and the same day's hour h - 1 present."""
    pos = {t[r]: r for r in rows}
    out = [(pos[t[r][:8] + f"{hh[r] - 1:02d}"], r) for r in rows
           if hh[r] >= 1 and (t[r][:8] + f"{hh[r] - 1:02d}") in pos]
    return np.array(out, dtype=np.int64).reshape(-1, 2)


def _onehot(h):
    O = np.zeros((len(h), 23))
    O[np.arange(len(h)), np.asarray(h) - 1] = 1.0
    return O


def ar_design(zprev, gz, li, rows, hh):
    """[z_{h-1}, g at lags -1, 0, +1 of the target rows, one-hot hour] (m, 300 + 300 + 23)."""
    return np.concatenate([zprev] + [gz[li[rows, l]] for l in range(li.shape[1])] + [_onehot(hh[rows])], 1)


def fit_ar(Xd, dz, lam):
    mu, sd = Xd.mean(0), Xd.std(0) + 1e-6
    Z = (Xd - mu) / sd
    ym = dz.mean(0)
    n = len(Z)
    coef = np.linalg.solve(Z.T @ Z + lam * n * np.eye(Z.shape[1]), Z.T @ (dz - ym))
    return {"mu": mu, "sd": sd, "ym": ym, "coef": coef, "lam": lam, "n": n}


def ar_step(m, Xd, zprev):
    return zprev + m["ym"] + ((Xd - m["mu"]) / m["sd"]) @ m["coef"]


def rollout(m, t, hh, rows, z0, gz, li):
    """Roll out every day of `rows` (all hours of the days to predict) from z0 {day: z at 00 UTC}.
    A missing hour reuses the nearest available row of the same day for its GFS features (counted).
    Returns ({time string: z} for the existing rows of the scored hours, n_missing_hours, days_without_z0)."""
    day = day_of(t[rows])
    out, miss, no0 = {}, 0, []
    for dd in sorted(set(day)):
        r = rows[day == dd]
        hrs = hh[r]
        if dd not in z0:
            no0.append(dd)
            continue
        z = z0[dd][None]
        if 0 in hrs:
            out[t[r[hrs == 0][0]]] = z[0]
        for h in range(1, 24):
            if h in hrs:
                rr = r[hrs == h][:1]
            else:
                miss += 1
                rr = r[np.abs(hrs - h).argmin()][None]
            Xd = np.concatenate([z] + [gz[li[rr, l]] for l in range(li.shape[1])] + [_onehot([h])], 1)
            z = ar_step(m, Xd, z)
            if h in SCORED and h in hrs:
                out[t[rr[0]]] = z[0]
    return out, miss, no0


# ---------------------------------------------------------------- correlations
def day_err_corr(P, Q, Y, t):
    """Correlation of the daily-mean normalised error fields of P and Q (over day x pixel x variable) and the raw
    normalised error correlation (over every scored value)."""
    day = day_of(t)
    ea, eb, ra, rb = [], [], 0.0, 0.0
    sab = saa = sbb = sa = sb = 0.0
    n = 0
    for dd in sorted(set(day)):
        m = day == dd
        a = (P[m].astype(np.float64) - Y[m]) / CNORM
        b = (Q[m].astype(np.float64) - Y[m]) / CNORM
        ea.append(a.mean(0).ravel())
        eb.append(b.mean(0).ravel())
        sab += (a * b).sum(); saa += (a * a).sum(); sbb += (b * b).sum(); sa += a.sum(); sb += b.sum(); n += a.size
    ea, eb = np.concatenate(ea), np.concatenate(eb)
    cov = sab / n - sa / n * sb / n
    raw = cov / np.sqrt((saa / n - (sa / n) ** 2) * (sbb / n - (sb / n) ** 2))
    return float(np.corrcoef(ea, eb)[0, 1]), float(raw)


def per_day_r(sse, nd):
    """(D, 4) per-day RMSE_v / C_v."""
    return np.sqrt(sse / nd[:, None]) / CNORM


# ---------------------------------------------------------------- (b) distances and gated coefficients
def daily_domain_mean(G, t):
    """{day: (4,) mean over the day's rows and the WRF domain of the interpolated GFS} from G (n, 2450, 4)."""
    day = day_of(t)
    dm = G.mean(1, dtype=np.float64)
    return {dd: dm[day == dd].mean(0) for dd in sorted(set(day))}


def mahalanobis(x, train):
    """x (n, k), train (m, k) -> distances (n,) to the training mean in the training covariance."""
    mu = train.mean(0)
    S = np.cov(train, rowvar=False)
    Si = np.linalg.inv(S)
    dx = x - mu
    return np.sqrt(np.einsum("ni,ij,nj->n", dx, Si, dx))


def gate_coef(W0, alpha, dg, kappa):
    """Per-day coefficients (D, 8, 4, 4) on [ens, zoo, LGBr, h00] for the gated blend.
    W0 (4, 3) base weights, alpha (4,), dg {group: (D,)}, kappa {group: float}."""
    D = len(next(iter(dg.values())))
    C = np.zeros((D, 8, 4, 4))
    for g, vs in GROUPS.items():
        delta = kappa.get(g, 0.0) * np.maximum(0.0, dg[g] - D0)
        for v in vs:
            tot = W0[v, 0] + W0[v, 1]
            we = np.clip(W0[v, 0] - delta, 0.0, tot)
            w = np.stack([we, tot - we, np.full(D, W0[v, 2])], 1)              # (D, 3)
            C[:, 1:, v, :3] = w[:, None]
            C[:, 0, v, :3] = (1 - alpha[v]) * w
            C[:, 0, v, 3] = alpha[v]
    return C


def gram_day_sse(G, C):
    """G (D, 8, 4, K, K), C (D, 8, 4, K) -> per-day SSE (D, 4)."""
    return np.einsum("dhvi,dhvij,dhvj->dv", C, G, C)


def fit_kappa(G_list, n_list, dg_list, W0, alpha, group):
    """kappa of one group minimising the mean over the group's variables of pooled RMSE_v / C_v (grid)."""
    vs = list(GROUPS[group])
    best, arg, curve = np.inf, 0.0, []
    for k in KAPPA_GRID:
        sse = 0.0
        for G, dg in zip(G_list, dg_list):
            sse = sse + gram_day_sse(G, gate_coef(W0, alpha, dg, {group: k})).sum(0)
        N = sum(float(n.sum()) for n in n_list)
        obj = float((np.sqrt(sse[vs] / N) / CNORM[vs]).mean())
        curve.append(obj)
        if obj < best - 1e-15:
            best, arg = obj, float(k)
    return arg, curve


# ---------------------------------------------------------------- (c) A + B / N
def fit_ab(N, r):
    """Least-squares r = A + B / N for each column of r (len(N), 4) -> A (4,), B (4,), rms residual (4,)."""
    X = np.c_[np.ones(len(N)), 1.0 / np.asarray(N, float)]
    coef, *_ = np.linalg.lstsq(X, r, rcond=None)
    res = r - X @ coef
    return coef[0], coef[1], np.sqrt((res ** 2).mean(0))


# ---------------------------------------------------------------- L94 verdict
def l94(v1_gain, v1_p5, v1_blocks, vm_gain):
    pos = int(sum(b > 0 for b in v1_blocks))
    checks = {"V1_gain>=+0.0015": bool(v1_gain >= L94_GAIN), "V1_p5>0": bool(v1_p5 > L94_P5),
              f">={L94_BLOCKS}_of_{len(v1_blocks)}_V1_blocks_positive": bool(pos >= L94_BLOCKS),
              "VM_not_below_-0.0015": bool(vm_gain >= L94_VETO)}
    return {"pass": bool(all(checks.values())), "checks": checks, "V1_blocks_positive": pos}
