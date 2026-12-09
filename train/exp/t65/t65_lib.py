"""T65 shared code (odd/tasks/model-iteration.md T65, S32; pre-registration in train/exp/t65/PREREG.md).

Rollout v2 member R2: the T54/T58 linear PC-space rollout (train/exp/t58/t54_lib.py) with
  - state = top k PCs per variable (k in K_SET), GFS features as T54 (top 25 PCs at lags -1, 0, +1, hour one-hot);
  - per target hour h = 1..23 a weighted ridge (zoo.member's ridge: weighted standardisation, unpenalised weighted
    intercept, penalty lam * sum(w) * I, rows below 1e-4 of the max weight dropped) with
    w = exp(-0.5 (|h' - h| / SIG)^2) * exp(-age / TAU), age vs the last fitting time (zoo.Context.tsd);
  - bagging over LAM_SET x K_SET (6 rollouts), R2 = float64 mean of the back-projected fields, RH clipped after.
Weightings: "hl_tau30" (the candidate), "tau30" (one pooled fit, recency only) and "hl" (hour kernel only) -- the
last two are diagnostics only.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "..", "t58"), os.path.join(HERE, "..", "..")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from common import C as CNORM  # noqa: E402
import t54_lib as A  # noqa: E402

K_SET = (75, 150)
LAM_SET = (0.03, 0.1, 0.3)
KMAX = max(K_SET)
SIG, TAU = 2.0, 30.0
WEIGHTINGS = ("hl_tau30", "tau30", "hl")


class Basis2:
    """t54_lib.Basis with up to KMAX components per variable; z / back take the number of components k."""

    def __init__(self, Yf, kmax=KMAX):
        self.mu = Yf.mean(0, dtype=np.float64)                                   # (2450, 4)
        self.V, self.evr = [], {}
        ev = []
        for v in range(4):
            a = Yf[..., v].astype(np.float64) - self.mu[:, v]
            w, U = np.linalg.eigh(a.T @ a)
            self.V.append(U[:, ::-1][:, :kmax].copy())
            ev.append(w[::-1])
        self.evr = {k: [round(float(w[:k].sum() / w.sum()), 4) for w in ev] for k in K_SET}

    def z(self, F, k):
        """(n, 2450, 4) -> (n, 4k)."""
        return np.concatenate([(F[..., v].astype(np.float64) - self.mu[:, v]) @ self.V[v][:, :k] / CNORM[v]
                               for v in range(4)], 1)

    def back(self, z, k):
        """(n, 4k) -> (n, 2450, 4) float64."""
        out = np.empty((len(z), 2450, 4))
        for v in range(4):
            out[..., v] = self.mu[:, v] + (z[:, v * k:(v + 1) * k] * CNORM[v]) @ self.V[v][:, :k].T
        return out


def _cols(k):
    """Feature columns (of the KMAX design) and target columns for state size k."""
    st = np.concatenate([v * KMAX + np.arange(k) for v in range(4)])
    nf = 4 * KMAX + 4 * A.K_GFS * len(A.AR_LAGS) + 23                    # = t54_lib.ar_design columns
    return np.concatenate([st, np.arange(4 * KMAX, nf)]), st


def fit_models(Xd, dz, hh_tgt, age, weighting):
    """{(k, lam): {h: model}} for h = 1..23 (pooled 'tau30': the same model for every h).
    Xd (m, p) KMAX design, dz (m, 4 KMAX) increments, hh_tgt (m,) target hours, age (m,) days."""
    rec = np.exp(-age / TAU) if weighting in ("hl_tau30", "tau30") else np.ones(len(age))
    cols = {k: _cols(k) for k in K_SET}
    models = {(k, lam): {} for k in K_SET for lam in LAM_SET}
    hs = [None] if weighting == "tau30" else list(range(1, 24))
    for h in hs:
        w = rec if h is None else rec * np.exp(-0.5 * ((hh_tgt - h) / SIG) ** 2)
        sel = w > 1e-4 * w.max()
        ww, X, Y = w[sel], Xd[sel], dz[sel]
        sw = ww.sum()
        mu = (ww[:, None] * X).sum(0) / sw
        sd = np.sqrt((ww[:, None] * (X - mu) ** 2).sum(0) / sw) + 1e-6
        Z = (X - mu) / sd
        ym = (ww[:, None] * Y).sum(0) / sw
        Zw = Z * ww[:, None]
        G = Zw.T @ Z
        R = Zw.T @ (Y - ym)
        for k in K_SET:
            fc, tc = cols[k]
            Gk = G[np.ix_(fc, fc)]
            for lam in LAM_SET:
                coef = np.linalg.solve(Gk + lam * sw * np.eye(len(fc)), R[np.ix_(fc, tc)])
                m = {"mu": mu[fc], "sd": sd[fc], "ym": ym[tc], "coef": coef, "n": int(sel.sum())}
                for hh in (range(1, 24) if h is None else (h,)):
                    models[(k, lam)][hh] = m
    return models


def rollout2(mh, t, hh, rows, z0, gz, li):
    """t54_lib.rollout with a per-hour model mh[h].  Returns ({time: z} at the scored hours, n_missing, days_no_z0)."""
    day = A.day_of(t[rows])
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
            Xd = np.concatenate([z] + [gz[li[rr, l]] for l in range(li.shape[1])] + [A._onehot([h])], 1)
            m = mh[h]
            z = z + m["ym"] + ((Xd - m["mu"]) / m["sd"]) @ m["coef"]
            if h in A.SCORED and h in hrs:
                out[t[rr[0]]] = z[0]
    return out, miss, no0


def ar2_member(ctx, fold, z0_fields, li, tv, fill, weighting="hl_tau30"):
    """R2 on the rows tv (time strings) of `fold` (V1 / VM validation rows, full = test rows).
    z0_fields {day: (2450, 4) 00 UTC model field}; fill (len(tv), 70, 35, 4) for rows without a rollout state.
    Returns (R2 float32 (n, 70, 35, 4) RH clipped, {(k, lam): component float32 RH not clipped}, info)."""
    assert weighting in WEIGHTINGS
    tri, pri = ctx.rows(fold)
    B = Basis2(ctx.Yf[tri])
    gz = B.z(ctx.G, A.K_GFS)
    zf = np.full((ctx.ntr, 4 * KMAX), np.nan)
    zf[tri] = B.z(ctx.Yf[tri], KMAX)
    pr = A.transitions(ctx.t, ctx.hh, tri)
    Xd = A.ar_design(zf[pr[:, 0]], gz, li, pr[:, 1], ctx.hh)
    assert Xd.shape[1] == _cols(KMAX)[0].size, Xd.shape
    dz = zf[pr[:, 1]] - zf[pr[:, 0]]
    age = ctx.tsd[tri].max() - ctx.tsd[pr[:, 1]]
    models = fit_models(Xd, dz, ctx.hh[pr[:, 1]], age, weighting)
    del Xd, dz, zf
    days = sorted(z0_fields)
    F0 = np.stack([z0_fields[x] for x in days])
    acc = np.zeros((len(tv), 2450, 4))
    comps, info = {}, {"weighting": weighting, "n_transitions": int(len(pr)), "basis_evr": B.evr, "components": {}}
    have_all = None
    for (k, lam), mh in models.items():
        z0 = dict(zip(days, B.z(F0, k)))
        out, miss, no0 = rollout2(mh, ctx.t, ctx.hh, pri, z0, gz, li)
        have = np.array([x in out for x in tv])
        have_all = have if have_all is None else have_all & have
        Z = np.stack([out[x] if x in out else np.zeros(4 * k) for x in tv])
        P = B.back(Z, k)
        acc += P
        comps[(k, lam)] = P.reshape(-1, 70, 35, 4).astype(np.float32)
        info["components"][f"k{k}_lam{lam}"] = {"missing_hours": miss, "days_without_00": no0,
                                                "n_fit_rows_h1": mh[1]["n"], "z_absmax": float(np.abs(Z).max())}
    P = (acc / len(models)).reshape(-1, 70, 35, 4)
    P[~have_all] = fill[~have_all]
    for c in comps.values():
        c[~have_all] = fill[~have_all]
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    info["scored_rows_filled"] = int((~have_all).sum())
    assert np.isfinite(P).all()
    return P.astype(np.float32), comps, info
