"""T83 shared code (odd/tasks/model-iteration.md T83, S41; rules in train/exp/t83/PREREG.md).

ar_member83  = train/exp/t58/t58_lib.ar_member with the rh_phys flag of the inner 00 UTC model as a parameter
               (rh_phys=False gives the T58 rollout exactly; checked in the validation kernel).
materialize83 = t50_lib.materialize with separate member weights at 00 UTC (W00) and per-row alphas.
Item 1: 00 UTC RH weights with the zoo weight moved to the U-Net slot; closed-form alpha fits.
Item 2: closed-form lambda fits of Q + lambda_g D_g on the groups RH 00, RH 03-21, V all hours.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t58"), os.path.join(HERE, "..", "t29"),
           os.path.join(HERE, "..", "t25"), os.path.join(HERE, "..", "t50")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import t54_lib as A  # noqa: E402  (the t58 byte copy)

LAM_MAX = 0.5
GROUPS2 = ("RH00", "RH03", "V")
KILL_DR00, KILL_VM = 0.015, -0.0015
BUILD_GAIN = 0.0003


def ar_member83(ctx, d, Xg, fold, h00_model, li, H, rh_phys=False):
    """t58_lib.ar_member; the inner 00 UTC model (lambda choice) uses `rh_phys`."""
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
    mdl_a = H.fit_h00(d, Xg, tra[ctx.hh[tra] == 0], lam=0.01, rh_phys=rh_phys)
    r0b = trb[ctx.hh[trb] == 0]
    z0b = dict(zip(A.day_of(ctx.t[r0b]), B.z(H.predict_h00(mdl_a, d["Xtr"][r0b], Xg[r0b]).reshape(-1, 2450, 4))))
    scb = trb[np.isin(ctx.hh[trb], A.SCORED[1:])]
    inner_sse = {}
    for lam in A.LAM_GRID:
        m = A.fit_ar(Xa, dza, lam)
        out, _, _ = A.rollout(m, ctx.t, ctx.hh, trb, z0b, gz, li)
        inner_sse[lam] = float(sum(((out[ctx.t[r]] - zf[r]) ** 2).sum() for r in scb if ctx.t[r] in out))
    lam = min(inner_sse, key=inner_sse.get)
    pr = A.transitions(ctx.t, ctx.hh, tri)
    m = A.fit_ar(A.ar_design(zf[pr[:, 0]], gz, li, pr[:, 1], ctx.hh), zf[pr[:, 1]] - zf[pr[:, 0]], lam)
    r0 = pri[ctx.hh[pri] == 0]
    G0 = ctx.G[r0].reshape(-1, 70, 35, 4)
    z0 = dict(zip(A.day_of(ctx.t[r0]), B.z(H.predict_h00(h00_model, ctx.X[r0], G0).reshape(-1, 2450, 4))))
    out, miss, no0 = A.rollout(m, ctx.t, ctx.hh, pri, z0, gz, li)
    info = {"lam": lam, "rh_phys_inner": rh_phys, "missing_hours_in_rollout": miss, "days_without_00": no0}
    return B, out, info


def w00_zoo0(W, zoo_idx, slot_idx, v=0):
    """Copy of the (4, M) weights with variable v's zoo weight moved to the slot members (split equally)."""
    W = np.array(W, np.float64)
    z = W[v, zoo_idx]
    W[v, zoo_idx] = 0.0
    for i in slot_idx:
        W[v, i] += z / len(slot_idx)
    assert np.allclose(W.sum(1), 1)
    return W


def materialize83(Ps, H0, W, W00, alpha_rows, m0):
    """Blend (scored rows): W (4, M) at 03-21 UTC, W00 (4, M) at 00 UTC; at 00 UTC alpha * H0 + (1 - alpha) * blend
    with alpha_rows (n, 4).  With W00 = W and constant alpha it equals t50_lib.materialize."""
    W = np.asarray(W, np.float32)
    W00 = np.asarray(W00, np.float32)
    Q = sum(Ps[i] * W[:, i] for i in range(len(Ps)) if np.any(W[:, i]))
    B0 = sum(Ps[i][m0] * W00[:, i] for i in range(len(Ps)) if np.any(W00[:, i]))
    a = np.asarray(alpha_rows, np.float32)[m0][:, None, None, :]
    Q[m0] = a * H0[m0] + (1 - a) * B0
    return Q


def blend00(Ps, W00, m0, v=0):
    """Non-h00 blend of variable v at the 00 UTC rows (float64)."""
    return sum(Ps[i][m0][..., v].astype(np.float64) * float(W00[v, i]) for i in range(len(Ps)) if W00[v, i] != 0)


def per_day_sums(day_rows, a, b):
    """{day: (sum a*b, sum b*b)} over rows grouped by day_rows (a, b float64 arrays with rows first)."""
    out = {}
    for dd in sorted(set(day_rows)):
        m = day_rows == dd
        out[dd] = (float((a[m] * b[m]).sum()), float((b[m] * b[m]).sum()))
    return out


def ratio(sums, days, lo, hi):
    num = sum(sums[x][0] for x in days)
    den = sum(sums[x][1] for x in days)
    return float(np.clip(num / den, lo, hi)) if den > 0 else 0.0, num, den


def june_block(day):
    """Calendar 5-day block of a June day string YYYYMMDD (0..5)."""
    assert day[:6] == "202406", day
    return min((int(day[6:8]) - 1) // 5, 5)


def group_mask(hv, g):
    """(row mask, variable) of an item-2 group."""
    if g == "RH00":
        return hv == 0, 0
    if g == "RH03":
        return hv != 0, 0
    assert g == "V"
    return np.ones(len(hv), bool), 3


def lam_sums(Q, Y, Dfull, hv, days_rows):
    """{group: {day: (sum (Y-Q) D, sum D^2)}} with Dfull (n, 70, 35, 4) = D broadcast to the rows."""
    out = {}
    for g in GROUPS2:
        m, v = group_mask(hv, g)
        e = np.zeros(len(hv), np.float64)
        dd = np.zeros(len(hv), np.float64)
        e[m] = ((Y[m][..., v].astype(np.float64) - Q[m][..., v].astype(np.float64)) * Dfull[m][..., v]).sum((1, 2))
        dd[m] = (Dfull[m][..., v] ** 2).sum((1, 2))
        out[g] = {}
        for x in sorted(set(days_rows)):
            r = days_rows == x
            out[g][x] = (float(e[r].sum()), float(dd[r].sum()))
    return out


def apply_lam(Q, Dfull, hv, lam_rows):
    """Q + sum_g lam_g D_g with lam_rows {group: (n,) per-row lambda}; RH clipped."""
    Q = Q.copy()
    for g in GROUPS2:
        m, v = group_mask(hv, g)
        Q[m, ..., v] += (lam_rows[g][m][:, None, None] * Dfull[m][..., v]).astype(np.float32)
    Q[..., 0] = np.clip(Q[..., 0], 0, 100)
    return Q
