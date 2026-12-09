"""T86 shared code (odd/tasks/model-iteration.md T86, S41, S42; rules in train/exp/t86/PREREG.md).

member86 = train/exp/t66/t66_lib.member66 (zoo43 a1 hour-local fits / zoo.member global fit, extra per-row dry weight)
with three optional changes per variant, all inside one pass per group (the design matrix is built once):
  ll   : hour-local fits get the columns d = hour - h and d^2, standardised, unpenalised (item a)
  neff : penalty lam * n_eff(base) / n_eff(variant) for dry-weighted fits (item b)
  sat  : GFS input columns soft-saturated beyond the per-hour training p0.5 / p99.5 (item c-sat)
Variants without any change ("base", "tau10") run the member66 arithmetic exactly (same order of operations).
Optional in-sample diagnostic: residual at exactly hour h on the training rows of hour h (item a).
Only the scored hours 03..21 UTC are predicted; the other rows are NaN; RH clipped to [0, 100] as zoo / zoo43.
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t29"), os.path.join(HERE, "..", "t66")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import t66_lib as D6  # noqa: E402

NON0 = tuple(range(3, 24, 3))
HL4 = ("HLc5", "HLd_tau30", "HLg_lag6", "HLf_lag0")
SAT_Q = 0.005
# variant name -> (dry spec name or None, ll, neff, sat)
VARIANTS = {}
for _ll in (False, True):
    for _sat in (False, True):
        for _dry, _nf in ((None, False), ("tau10", False), ("tau10", True)):
            _name = "_".join([x for x, on in (("ll", _ll), ("sat", _sat)) if on]
                             + ([("tau10n" if _nf else "tau10")] if _dry else []))
            VARIANTS[_name or "base"] = (_dry, _ll, _nf, _sat)
P1 = [k for k, v in VARIANTS.items() if not v[1]]          # no LL: base tau10 tau10n sat sat_tau10 sat_tau10n
P2 = [k for k, v in VARIANTS.items() if v[1]]              # LL variants
# diagnostic trigger (PREREG): |bias| at 03 or 21 UTC
TRIG_HOURS = (3, 21)
TRIG = {0: 0.3, 1: 0.05}                                   # RH (%), T (K)


def names_for(items):
    """(base variant, dry variant) for a set of zoo-level items among 'a', 'b', 's'."""
    pre = [x for x, it in (("ll", "a"), ("sat", "s")) if it in items]
    base = "_".join(pre) or "base"
    dry = "_".join(pre + ["tau10n" if "b" in items else "tau10"])
    assert base in VARIANTS and dry in VARIANTS, (base, dry)
    return base, dry


def alias(name, sig):
    """GLtau30 (sig None) has no LL terms: its LL variants are the plain ones."""
    if sig is not None or not VARIANTS[name][1]:
        return name
    dry, _, nf, sat = VARIANTS[name]
    for k, v in VARIANTS.items():
        if v == (dry, False, nf, sat):
            return k
    raise KeyError(name)


def neff(w):
    return float(w.sum() ** 2 / (w ** 2).sum())


def sat_bounds(A, hh, tri, q=SAT_Q):
    """Per hour of day (24, p): lo, hi = p_q / p_(1-q), sd over the training rows `tri` of that hour."""
    p = A.shape[1]
    lo, hi, sd = (np.full((24, p), np.nan) for _ in range(3))
    for h in range(24):
        r = tri[hh[tri] == h]
        if len(r) < 2:
            continue
        lo[h], hi[h] = np.quantile(A[r], [q, 1 - q], axis=0)
        sd[h] = A[r].std(0)
    return lo, hi, sd


def saturate(A, hh, lo, hi, sd):
    """Soft saturation: inside [lo, hi] unchanged; excess e beyond -> sd (sqrt(1 + 2 e / sd) - 1) (mirror below).
    Hours without bounds (no training rows) pass unchanged."""
    L, H = lo[hh], hi[hh]
    S = np.maximum(np.nan_to_num(sd[hh], nan=1.0), 1e-6)
    out = A.copy()
    e = A - H
    m = np.isfinite(H) & (e > 0)
    out[m] = H[m] + S[m] * (np.sqrt(1 + 2 * e[m] / S[m]) - 1)
    e = L - A
    m = np.isfinite(L) & (e > 0)
    out[m] = L[m] - S[m] * (np.sqrt(1 + 2 * e[m] / S[m]) - 1)
    return out


def member86(ctx, tri, pri, names, lags=(-2, -1, 0, 1, 2), ns=3, sig=None, tau=None, lam=0.03, diag=False):
    """({name: (len(pri), 70, 35, 4) float32}, diag, info) with NaN outside 03..21 UTC, RH clipped; names from VARIANTS.
    diag (if requested): {name: dict of (8, 2450, 4) weighted / unweighted in-sample residual sums at exactly hour h
    on the training rows of hour h, and the weight sums / counts (8,)} (slot b = h // 3; slot 0 unused)."""
    assert tri.max() < ctx.ntr, "fit rows must be training rows"
    hl = sig is not None
    names = list(names)
    assert all(alias(k, sig) == k for k in names), f"LL variants requested for a global member: {names}"
    li = ctx.lag_rows(lags)
    rec = np.ones(len(tri)) if tau is None else np.exp(-(ctx.tsd[tri].max() - ctx.tsd[tri]) / tau)
    E = {"tau10": D6.dry_weight(ctx, tri, D6.SPECS["tau10"])}
    off = range(-(ns // 2), ns // 2 + 1)
    htr, hpr = ctx.hh[tri], ctx.hh[pri]
    keep = ~np.isin(htr, (0,))                                         # a1: 00 UTC rows out of the hour-local fits
    P = {k: ctx.G[pri].copy() for k in names}
    need_sat = any(VARIANTS[k][3] for k in names)
    D = {k: dict(wr=np.zeros((8, 2450, 4)), ur=np.zeros((8, 2450, 4)), ws=np.zeros(8), n=np.zeros(8))
         for k in names} if diag else None
    sat_info = {"n_cols": 0, "frac_train_changed": 0.0, "frac_pred_changed": 0.0, "groups": 0}
    ratios = []
    done = np.zeros(len(pri), bool)
    for g in ctx.groups:
        pix = np.flatnonzero(ctx.gid == g)
        i0, j0 = ctx.PI[pix[0]], ctx.PJ[pix[0]]
        A = np.concatenate([ctx.X[li[:, l]][:, np.clip(i0 + di, 0, 16), np.clip(j0 + dj, 0, 12)]
                            for l in range(len(lags)) for di in off for dj in off], 1).astype(np.float64)
        pg = A.shape[1]
        if sig is None:
            A = np.c_[A, ctx.harm]
        designs = {False: (A[tri], A[pri])}
        if need_sat:
            lo, hi, sd = sat_bounds(A[:, :pg], ctx.hh, tri)
            As = A.copy()
            As[:, :pg] = saturate(A[:, :pg], ctx.hh, lo, hi, sd)
            designs[True] = (As[tri], As[pri])
            ch = As[:, :pg] != A[:, :pg]
            sat_info["n_cols"] = int(pg)
            sat_info["frac_train_changed"] += float(ch[tri].mean())
            sat_info["frac_pred_changed"] += float(ch[pri].mean())
            sat_info["groups"] += 1
        Rt_all = (ctx.Yf[np.ix_(tri, pix)] - ctx.G[np.ix_(tri, pix)]).reshape(len(tri), -1).astype(np.float64)
        for h in ([None] if sig is None else NON0):
            pm = np.isin(hpr, NON0) if h is None else hpr == h
            if not pm.any():
                continue
            if h is None:
                w0 = rec                                               # zoo.member: w = rec (all rows)
            else:
                w0 = rec * np.exp(-0.5 * (np.abs(htr - h) / sig) ** 2) * keep   # zoo43 a1 order of operations
            ip = np.flatnonzero(pm)
            nb = None
            for k in names:
                dry, ll, nf, st = VARIANTS[k]
                Atr, Apr = designs[st]
                Ap = Apr[pm]
                w = w0 if dry is None else w0 * E[dry]
                sel = w > 1e-4 * w.max()
                ww, At, Rt = w[sel], Atr[sel], Rt_all[sel]
                if ll:
                    dh = (htr[sel] - h).astype(np.float64)
                    At = np.c_[At, dh, dh * dh]
                    Ap = np.c_[Ap, np.zeros((len(Ap), 2))]
                sw = ww.sum()
                mu = (ww[:, None] * At).sum(0) / sw
                sd_ = np.sqrt((ww[:, None] * (At - mu) ** 2).sum(0) / sw) + 1e-6
                Zs = (At - mu) / sd_
                rm = (ww[:, None] * Rt).sum(0) / sw
                Zw = Zs * ww[:, None]
                if not (ll or nf):                                     # member66 arithmetic, unchanged
                    cf = np.linalg.solve(Zw.T @ Zs + lam * sw * np.eye(Zs.shape[1]), Zw.T @ (Rt - rm))
                else:
                    lam_k = lam
                    if nf:
                        nb = neff(w0) if nb is None else nb
                        lam_k = lam * nb / neff(w)
                        ratios.append(nb / neff(w))
                    dg = np.ones(Zs.shape[1])
                    if ll:
                        dg[-2:] = 0.0
                    cf = np.linalg.solve(Zw.T @ Zs + lam_k * sw * np.diag(dg), Zw.T @ (Rt - rm))
                P[k][np.ix_(ip, pix)] += (((Ap - mu) / sd_) @ cf + rm).reshape(len(ip), len(pix), 4)
                if diag:
                    for hd in ([h] if h is not None else NON0):
                        it = np.flatnonzero(htr == hd)
                        if not len(it):
                            continue
                        Ai = Atr[it]
                        if ll:
                            Ai = np.c_[Ai, np.zeros((len(it), 2))]
                        res = (Rt_all[it] - (((Ai - mu) / sd_) @ cf + rm)).reshape(len(it), len(pix), 4)
                        wi = w[it]
                        b = hd // 3
                        D[k]["wr"][b, pix] += (wi[:, None, None] * res).sum(0)
                        D[k]["ur"][b, pix] += res.sum(0)
                        D[k]["ws"][b] = wi.sum()
                        D[k]["n"][b] = len(it)
        done |= np.isin(hpr, NON0)
    out = {}
    for k in names:
        Q = P[k].reshape(len(pri), 70, 35, 4)
        Q[~done] = np.nan
        Q[..., 0] = np.clip(Q[..., 0], 0, 100)
        out[k] = Q
    if sat_info["groups"]:
        for x in ("frac_train_changed", "frac_pred_changed"):
            sat_info[x] /= sat_info["groups"]
    info = {"sat": sat_info}
    if ratios:
        info["neff_ratio"] = {"mean": float(np.mean(ratios)), "min": float(np.min(ratios)),
                              "max": float(np.max(ratios)), "n_fits": len(ratios)}
    return out, D, info


def diag_summary(Dk, groups_pix):
    """{hour: {...}} from one variant's diag sums over the pixels that were fitted (groups_pix)."""
    out = {}
    for b in range(1, 8):
        if not Dk["n"][b]:
            continue
        wm = Dk["wr"][b, groups_pix] / Dk["ws"][b]                     # per-pixel weighted mean residual
        um = Dk["ur"][b, groups_pix] / Dk["n"][b]
        out[str(3 * b)] = {"w_mean": wm.mean(0).round(5).tolist(), "u_mean": um.mean(0).round(5).tolist(),
                           "w_pixel_rms": np.sqrt((wm ** 2).mean(0)).round(5).tolist(),
                           "n_rows": int(Dk["n"][b]), "w_sum": float(Dk["ws"][b])}
    return out


def triggered(summ):
    """PREREG trigger over {member: {variant: diag_summary}} (hour-local members, base / tau10 weights)."""
    hits = []
    for m in HL4:
        for k in ("base", "tau10"):
            for h in TRIG_HOURS:
                s = summ.get(m, {}).get(k, {}).get(str(h))
                if s is None:
                    continue
                for v, thr in TRIG.items():
                    if abs(s["w_mean"][v]) > thr:
                        hits.append([m, k, h, ["RH", "T"][v], s["w_mean"][v]])
    return bool(hits), hits


def range_bounds(Y, hh, rows):
    """(8, 70, 35, 4) min, max, sd of the training WRF Y (n, 70, 35, 4) over `rows` at each scored hour."""
    mn, mx, sd = (np.full((8, 70, 35, 4), np.nan, np.float64) for _ in range(3))
    for b in range(8):
        r = rows[hh[rows] == 3 * b]
        x = Y[r].astype(np.float64)
        mn[b], mx[b], sd[b] = x.min(0), x.max(0), x.std(0)
    return mn, mx, sd


def range_clip(Q, hq, bounds, m, chans=(0, 1)):
    """Clip channels `chans` of Q (scored rows, hours hq) to [min - m sd, max + m sd] per pixel x hour; RH to [0, 100]."""
    mn, mx, sd = bounds
    Q = Q.copy()
    b = hq // 3
    for v in chans:
        lo = (mn[b, ..., v] - m * sd[b, ..., v]).astype(np.float32)
        hi = (mx[b, ..., v] + m * sd[b, ..., v]).astype(np.float32)
        Q[..., v] = np.minimum(np.maximum(Q[..., v], lo), hi)
    Q[..., 0] = np.clip(Q[..., 0], 0, 100)
    return Q


def passes(g):
    """PREREG pass rule on {fold: gain}."""
    return bool(g["V1"] >= 0.0003 and g["V2"] >= 0.0003 and g["DT"] >= 0.0 and g["VM"] >= -0.0015)
