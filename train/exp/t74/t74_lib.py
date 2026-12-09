"""T74 shared code (odd/tasks/model-iteration.md T74, S36; rules in train/exp/t74/PREREG.md).

  calendar / GFS helpers : second_difference, daily_domain_mean_rh, dry_tail, collapses
  (a) seam features      : SeamBasis (J_c = X(c) - [2 X(c-1) - X(c-2)] at c = 06, 12, 18 UTC on the interpolated GFS,
                           minus its training mean; per variable the domain mean + K_PC principal components; cumulated
                           K_h = sum_{c <= h} J_c), ridge_gcv, member74 (zoo43 a1 / zoo.member with extra columns)
  (b) scale split        : block_low (30 x 21 km block means = 7 x 5 blocks of 10 x 7 WRF pixels, block-constant)
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t29")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

CYCLES = (6, 12, 18)
K_PC = 4
DRY_FRAC = 0.15
COLLAPSE_SHARE = 0.75
V2_START = "20240616"
NON0 = tuple(range(3, 24, 3))
CNORM = np.array([25.360, 2.0652, 2.6776, 2.0876])
GCV_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)     # lambda / n_rows


def day_of(t):
    return np.array([s[:8] for s in t])


# ---------------------------------------------------------------- calendar / GFS helpers
def prev_rows(t, back):
    """Row index of the same day's hour h - back (-1 if absent) for every row of the time strings t."""
    pos = {k: i for i, k in enumerate(t)}
    out = np.full(len(t), -1, np.int64)
    for i, k in enumerate(t):
        h = int(k[-2:]) - back
        if h >= 0:
            out[i] = pos.get(f"{k[:8]}{h:02d}", -1)
    return out


def second_difference(t, G):
    """(ok (n,), J (n, ...)) with J = G(h) - 2 G(h-1) + G(h-2) inside the same day; nan where h-1 or h-2 is absent."""
    p1, p2 = prev_rows(t, 1), prev_rows(t, 2)
    ok = (p1 >= 0) & (p2 >= 0)
    J = np.full(G.shape, np.nan, np.float32)
    J[ok] = G[ok] - 2 * G[p1[ok]] + G[p2[ok]]
    return ok, J


def daily_domain_mean_rh(G, t):
    """{day: mean over the day's rows and the WRF domain of the interpolated GFS RH} (G (n, 2450, 4))."""
    day = day_of(t)
    m = G[..., 0].mean(1, dtype=np.float64)
    return {x: float(m[day == x].mean()) for x in sorted(set(day))}


def _date(x):
    return pd.Timestamp(f"{x[:4]}-{x[4:6]}-{x[6:8]}")


def dry_tail(days, rh, frac=DRY_FRAC):
    """Driest ~frac of the days in runs of >= 2 consecutive calendar days, 1-day buffers.
    Threshold q runs over the sorted daily RH values; S_q = {RH <= q}; kept = days of S_q in runs of >= 2 consecutive
    calendar days; the first q with |kept| >= round(frac N) wins.  Buffers = the training days adjacent (+-1 calendar
    day) to a kept run and not kept.  Returns (held_out, buffers, info)."""
    days = list(days)
    n_hold = int(round(frac * len(days)))
    dt = [_date(x) for x in days]
    for q in np.sort(rh):
        S = [i for i in range(len(days)) if rh[i] <= q]
        runs, cur = [], []
        for i in S:
            if cur and (dt[i] - dt[cur[-1]]).days == 1:
                cur.append(i)
            else:
                if cur:
                    runs.append(cur)
                cur = [i]
        if cur:
            runs.append(cur)
        keep = [r for r in runs if len(r) >= 2]
        kept = sorted(i for r in keep for i in r)
        if len(kept) >= n_hold:
            break
    held = [days[i] for i in kept]
    hs = set(held)
    buf = sorted({days[j] for r in keep for i in (r[0], r[-1]) for j in range(len(days))
                  if abs((dt[j] - dt[i]).days) == 1 and days[j] not in hs})
    info = {"n_target": n_hold, "n_held_out": len(held), "threshold_rh": float(q),
            "blocks": [[days[r[0]], days[r[-1]], len(r)] for r in keep]}
    return held, buf, info


def collapses(held):
    """PREREG: the dry-tail fold collapses to V2 if >= 75 % of its days lie in Jun 16-30."""
    return bool(np.mean([x >= V2_START for x in held]) >= COLLAPSE_SHARE)


# ---------------------------------------------------------------- (a) seam features
class SeamBasis:
    """Fitted on the GFS of training rows only (no WRF).  For every row of the given times: J_c at c in CYCLES (zero if
    the same day's c-1 / c-2 is missing), minus the training mean of J_c (per c, pixel, variable); per variable the
    domain mean and the first K_PC principal components (PCA of the centred J pooled over c and training days; scores
    in units of the training score sd; domain mean / its training sd); K_h = sum over c <= hour(row) of the per-c
    features (zero before 06 UTC).  features(t, G) -> (n, 4 (1 + K_PC))."""

    def __init__(self, t_tr, G_tr, k=K_PC):
        self.k = k
        J = self._jc(t_tr, G_tr)                                   # {c: (days, 2450, 4)}
        self.mean = {c: np.nanmean(J[c], 0) for c in CYCLES}
        Z = np.concatenate([np.nan_to_num(J[c] - self.mean[c]) for c in CYCLES]).astype(np.float64)
        self.V, self.sd, self.evr = [], [], []
        for v in range(4):
            a = Z[..., v]
            w, U = np.linalg.eigh(a.T @ a)
            U, w = U[:, ::-1][:, :k], w[::-1]
            self.V.append(U)
            self.evr.append(float(w[:k].sum() / w.sum()))
        F = self._proj(Z)
        self.sd = F.std(0) + 1e-9

    @staticmethod
    def _jc(t, G):
        day = day_of(t)
        days = sorted(set(day))
        pos = {k: i for i, k in enumerate(t)}
        out = {}
        for c in CYCLES:
            J = np.full((len(days), G.shape[1], 4), np.nan, np.float32)
            for i, x in enumerate(days):
                r = [pos.get(f"{x}{c - b:02d}") for b in (0, 1, 2)]
                if None not in r:
                    J[i] = G[r[0]] - 2 * G[r[1]] + G[r[2]]
            out[c] = J
        return out

    def _proj(self, Z):
        """Z (m, 2450, 4) centred -> (m, 4 (1 + k)) raw domain mean + PC scores."""
        return np.concatenate([np.c_[Z[..., v].mean(1), Z[..., v] @ self.V[v]] for v in range(4)], 1)

    def per_cycle(self, t, G):
        """{c: (days, 4 (1 + k)) standardised features}, days."""
        J = self._jc(t, G)
        days = sorted(set(day_of(t)))
        out = {}
        for c in CYCLES:
            Z = np.nan_to_num(J[c] - self.mean[c]).astype(np.float64)   # missing -> training mean (0 after centring)
            out[c] = self._proj(Z) / self.sd
        return out, days

    def features(self, t, G):
        """(len(t), 4 (1 + k)) cumulated seam features K_h for every row."""
        pc, days = self.per_cycle(t, G)
        di = {x: i for i, x in enumerate(days)}
        day, hh = day_of(t), np.array([int(s[-2:]) for s in t])
        F = np.zeros((len(t), pc[CYCLES[0]].shape[1]))
        for c in CYCLES:
            m = hh >= c
            F[m] += pc[c][[di[x] for x in day[m]]]
        return F


def ridge_gcv(F, R, wv, grid=GCV_GRID):
    """No-intercept multi-output ridge R ~ F b with lambda = g * n chosen by GCV (outputs weighted by wv).
    Returns (B (p, q), lambda/n)."""
    n = len(F)
    U, s, Vt = np.linalg.svd(F, full_matrices=False)
    UR = U.T @ R
    Rw = R * np.sqrt(wv)
    best, arg = np.inf, None
    for g in grid:
        lam = g * n
        f = s ** 2 / (s ** 2 + lam)
        fit = U @ (f[:, None] * UR)
        rss = (((R - fit) * np.sqrt(wv)) ** 2).sum()
        df = f.sum()
        gcv = rss / max(n - df, 1e-9) ** 2
        if gcv < best - 1e-18:
            best, arg = gcv, g
    lam = arg * n
    B = Vt.T @ ((s / (s ** 2 + lam))[:, None] * UR)
    assert np.isfinite(B).all() and np.isfinite(Rw).all()
    return B, arg


def member74(ctx, tri, pri, extra, lags=(-2, -1, 0, 1, 2), ns=3, sig=None, tau=None, lam=0.03):
    """train/exp/t66/t66_lib.member66 "base" (= zoo43 a1 hour-local / zoo.member global) with the columns of
    `extra` ((len(ctx.t), p) or None) appended to every group's design.  NaN outside 03..21 UTC, RH clipped."""
    assert tri.max() < ctx.ntr, "fit rows must be training rows"
    li = ctx.lag_rows(lags)
    rec = np.ones(len(tri)) if tau is None else np.exp(-(ctx.tsd[tri].max() - ctx.tsd[tri]) / tau)
    off = range(-(ns // 2), ns // 2 + 1)
    htr, hpr = ctx.hh[tri], ctx.hh[pri]
    keep = ~np.isin(htr, (0,))
    P = ctx.G[pri].copy()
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
        Atr, Apr = A[tri], A[pri]
        Rt_all = (ctx.Yf[np.ix_(tri, pix)] - ctx.G[np.ix_(tri, pix)]).reshape(len(tri), -1).astype(np.float64)
        for h in ([None] if sig is None else NON0):
            pm = np.isin(hpr, NON0) if h is None else hpr == h
            if not pm.any():
                continue
            w = rec if h is None else rec * np.exp(-0.5 * (np.abs(htr - h) / sig) ** 2) * keep
            Ap = Apr[pm]
            ip = np.flatnonzero(pm)
            sel = w > 1e-4 * w.max()
            ww, At, Rt = w[sel], Atr[sel], Rt_all[sel]
            sw = ww.sum()
            mu = (ww[:, None] * At).sum(0) / sw
            sd = np.sqrt((ww[:, None] * (At - mu) ** 2).sum(0) / sw) + 1e-6
            Zs = (At - mu) / sd
            rm = (ww[:, None] * Rt).sum(0) / sw
            Zw = Zs * ww[:, None]
            cf = np.linalg.solve(Zw.T @ Zs + lam * sw * np.eye(Zs.shape[1]), Zw.T @ (Rt - rm))
            P[np.ix_(ip, pix)] += (((Ap - mu) / sd) @ cf + rm).reshape(len(ip), len(pix), 4)
        done |= np.isin(hpr, NON0)
    Q = P.reshape(len(pri), 70, 35, 4)
    Q[~done] = np.nan
    Q[..., 0] = np.clip(Q[..., 0], 0, 100)
    return Q


# ---------------------------------------------------------------- (b) scale split
def block_means(F):
    """(..., 70, 35, k) -> (..., 7, 5, k) means over 10 x 7 pixel blocks (30 x 21 km)."""
    s = F.shape
    return F.reshape(*s[:-3], 7, 10, 5, 7, s[-1]).mean((-4, -2))


def block_up(B):
    """(..., 7, 5, k) -> (..., 70, 35, k) block-constant."""
    return np.repeat(np.repeat(B, 10, -3), 7, -2)


def block_low(F):
    return block_up(block_means(F.astype(np.float64))).astype(np.float32)
