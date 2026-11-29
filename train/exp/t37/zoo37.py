"""T37: new hour-local grouped ridge members for the zoo (extends train/exp/t29/zoo.py without editing it).

Same model family as t29 `zoo.member`: pixels that share their nearest GFS cell form a group (40 groups) and share one
design matrix; target = Y - gfs_to_wrf(X) at lag 0 (all 4 variables, all pixels of the group); for each scored hour h a
weighted ridge with weight exp(-0.5 (dh / sig)^2) * exp(-age / tau), features standardised with the weighted mean / sd
(+1e-6), weighted unpenalised intercept, penalty lam * sum(w) * I, float64 solve.

Implementation difference (exact, faster): the weight of a fitting row factorises into recency(row) x k(hour of day),
so per group the weighted moments [1, a] x [1, a, r] are accumulated once per hour of day (24 blocks, recency weights
inside) and combined per scored hour with k(q) -- no per-hour pass over the rows.  Row truncation is t29's
(w <= 1e-4 * max(w) dropped): hours of day that are only partly kept are recomputed on the kept rows.  --check
reproduces t29 HLb and HLd_tau30 to float16 rounding.

Pre-registered members (default: 3x3 cells, lags -2..2, sig 2 h, lam 0.1, no recency):
  N7g      7x7 cells, graded penalty lam * (1 + ring^2), ring = Chebyshev distance of the cell from the centre (0..3)
  N5t30    5x5 cells, recency tau 30 days
  S05      hour width sig 0.5 h
  S3       hour width sig 3 h
  T15      recency tau 15 days
  T60      recency tau 60 days
  RHtd     RH channel replaced by the dew point Td (Magnus, RH floored at 0.5 %) in the GFS features and in the target
           (Td(Y) - Td(G)); RH = 100 es(Td_pred) / es(T_pred) with the member's own predicted T, clipped to [0, 100]
  RHvp     same with the vapour pressure e = RH / 100 * es(T) (hPa): RH = 100 e_pred / es(T_pred)
  WTs      + flow-relative wind features at lags -1, 0, 1 on the 3x3 cells: speed S at every cell, and the along / cross
           components of each of the 8 outer cells' wind relative to the centre cell's GFS wind direction
           (u_c u0 + v_c v0) / max(S0, 0.1), (v_c u0 - u_c v0) / max(S0, 0.1)            (+75 features)
  WTp      WTs + a pixel-specific terrain block, solved jointly with the group design (exact block / Schur solve, one
           joint ridge per pixel): with the interpolated GFS wind (u, v) at the pixel at lags -1, 0, 1, speed S and the
           DEM gradient (gx, gy) of the competition static grid (slope and aspect in Cartesian form):
           upslope speed S * max(a, 0) with a = (u gx + v gy) / max(S, 0.1) the terrain slope along the wind, and
           cross-slope speed S * |c| with c = (u gy - v gx) / max(S, 0.1);  plus S * max(a, 0) * TPI_p.  Products of a
           wind feature with a per-pixel constant (S * slope, S * sin/cos aspect, S * TPI) are collinear with the
           speed term inside a per-pixel model, so they enter only through the direction-dependent terms above.
           (TPI = dem - mean of the 5x5 window, edge-replicated.)                     (+9 features per pixel)
  MD1      + the previous UTC day's daily mean of the 4 GFS variables on the 3x3 cells (+36 features)
  MD3      + the previous 1, 2 and 3 days' daily means (+108 features)
           (days per period, train and test separately; a missing day D-k falls back to D-k+1, ..., D-1 and then to
           the row's own lag-0 GFS, i.e. toward lag 0 as common.lag_index does; only past days are used)

  python train/exp/t37/zoo37.py --fold V1|VM|full [--members ...] [--out-dir train/exp/out/t37]
      saves m_<name>_<fold>.npy (float16, scored hours only, rows in time order) and zoo37_<fold>[_tag].json
  python train/exp/t37/zoo37.py --fold V1 --check     # reproduce t29 HLb / HLd_tau30 (no file written but the json)
"""
import argparse, json, os, resource, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t29")]
import numpy as np
import zoo as Z29                                                      # train/exp/t29/zoo.py (Context, SCORED)

SCORED = Z29.SCORED
OUT = Z29.OUT
DEF = dict(ns=3, lags=(-2, -1, 0, 1, 2), sig=2.0, tau=None, lam=0.1, graded=False, rh=None, wind=None, md=0)
MEMBERS = {"N7g": dict(ns=7, graded=True),
           "N5t30": dict(ns=5, tau=30.),
           "S05": dict(sig=0.5),
           "S3": dict(sig=3.0),
           "T15": dict(tau=15.),
           "T60": dict(tau=60.),
           "RHtd": dict(rh="td"),
           "RHvp": dict(rh="vp"),
           "WTs": dict(wind="s"),
           "WTp": dict(wind="p"),
           "MD1": dict(md=1),
           "MD3": dict(md=3)}
CHECK = {"HLb": dict(sig=2.0, lam=0.03), "HLd_tau30": dict(sig=2.0, lam=0.1, tau=30.)}


# ------------------------------------------------------------------ humidity transforms (T in K, RH in %)
def es_hpa(T):
    tc = T - 273.15
    return 6.112 * np.exp(17.62 * tc / (243.12 + tc))


def rh_to(kind, RH, T):
    if kind == "vp":
        return RH / 100.0 * es_hpa(T)
    tc = T - 273.15
    g = np.log(np.maximum(RH, 0.5) / 100.0) + 17.62 * tc / (243.12 + tc)
    return 243.12 * g / (17.62 - g) + 273.15                                    # dew point, K


def to_rh(kind, Q, T):
    e = Q if kind == "vp" else es_hpa(Q)
    return np.clip(100.0 * e / es_hpa(T), 0, 100)


# ------------------------------------------------------------------ context with the extra inputs
class Context37(Z29.Context):
    def __init__(self, d=None):
        super().__init__(d)
        n = len(self.t)
        self.Xh = {k: self.X.copy() for k in ("td", "vp")}                      # GFS with the RH channel transformed
        for k in self.Xh:
            self.Xh[k][..., 0] = rh_to(k, self.X[..., 0].astype(np.float64), self.X[..., 1].astype(np.float64))
        dem = self.d["dem"].astype(np.float64)                                  # (70, 35), row 0 = south
        lat, lon = self.d["wlat"].astype(np.float64), self.d["wlon"].astype(np.float64)
        dy = np.gradient(lat) * 111.2e3
        dx = np.gradient(lon) * 111.2e3 * np.cos(np.deg2rad(lat.mean()))
        self.gy = (np.gradient(dem, axis=0) / dy[:, None]).ravel()             # d h / d northward (m / m)
        self.gx = (np.gradient(dem, axis=1) / dx[None, :]).ravel()             # d h / d eastward
        pad = np.pad(dem, 2, mode="edge")
        win = np.mean([pad[i:i + 70, j:j + 35] for i in range(5) for j in range(5)], 0)
        self.tpi = (dem - win).ravel()
        # previous-day daily means per period (train rows 0..ntr-1, test rows after), fallback toward lag 0
        per = np.r_[np.zeros(self.ntr, int), np.ones(n - self.ntr, int)]
        dts = np.array([np.datetime64(f"{s[:4]}-{s[4:6]}-{s[6:8]}") for s in self.t])
        means = {}
        for p in (0, 1):
            for dd in np.unique(dts[per == p]):
                m = (per == p) & (dts == dd)
                means[(p, dd)] = self.X[m].mean(0)
        self._md = {}
        for k in (1, 2, 3):
            M = np.empty_like(self.X)
            for i in range(n):
                src = None
                for back in range(k, 0, -1):                                    # D-k, then D-k+1, ..., D-1
                    src = means.get((per[i], dts[i] - np.timedelta64(back, "D")))
                    if src is not None:
                        break
                M[i] = self.X[i] if src is None else src
            self._md[k] = M

    def cells(self, i0, j0, ns):
        off = range(-(ns // 2), ns // 2 + 1)
        return [(np.clip(i0 + di, 0, 16), np.clip(j0 + dj, 0, 12), max(abs(di), abs(dj))) for di in off for dj in off]

    def design(self, g, cfg):
        """Group design A (n_all, k) float64 and the per-feature penalty multiplier (k,)."""
        pix = np.flatnonzero(self.gid == g)
        i0, j0 = self.PI[pix[0]], self.PJ[pix[0]]
        X = self.X if cfg["rh"] is None else self.Xh[cfg["rh"]]
        li = self.lag_rows(cfg["lags"])
        cl = self.cells(i0, j0, cfg["ns"])
        cols, pen = [], []
        for l in range(len(cfg["lags"])):
            Xl = X[li[:, l]]
            for ci, cj, ring in cl:
                cols.append(Xl[:, ci, cj])
                pen += [(1 + ring ** 2) if cfg["graded"] else 1.0] * 4
        if cfg["wind"]:
            lw = self.lag_rows((-1, 0, 1))
            c3 = self.cells(i0, j0, 3)
            for l in range(3):
                Xl = self.X[lw[:, l]].astype(np.float64)
                u0, v0 = Xl[:, i0, j0, 2], Xl[:, i0, j0, 3]
                s0 = np.maximum(np.hypot(u0, v0), 0.1)
                for ci, cj, ring in c3:
                    u, v = Xl[:, ci, cj, 2], Xl[:, ci, cj, 3]
                    f = [np.hypot(u, v)]
                    if ring:
                        f += [(u * u0 + v * v0) / s0, (v * u0 - u * v0) / s0]
                    cols.append(np.stack(f, 1))
                    pen += [1.0] * len(f)
        for k in range(1, cfg["md"] + 1):
            for ci, cj, ring in self.cells(i0, j0, 3):
                cols.append(self._md[k][:, ci, cj])
                pen += [1.0] * 4
        return np.concatenate(cols, 1).astype(np.float64), np.asarray(pen, np.float64), pix

    def pixel_block(self, pix):
        """WTp pixel-specific terrain features (n_all, npix, 9) float64."""
        lw = self.lag_rows((-1, 0, 1))
        gx, gy, tpi = self.gx[pix], self.gy[pix], self.tpi[pix]
        out = []
        for l in range(3):
            Gl = self.G[lw[:, l]][:, pix].astype(np.float64)
            u, v = Gl[..., 2], Gl[..., 3]
            S = np.hypot(u, v)
            s = np.maximum(S, 0.1)
            a = (u * gx + v * gy) / s
            c = (u * gy - v * gx) / s
            up = S * np.maximum(a, 0)
            out += [up, S * np.abs(c), up * tpi]
        return np.stack(out, -1)


# ------------------------------------------------------------------ fast grouped hour-local ridge
def _hour_k(sig, h):
    q = np.arange(24)
    dh = np.minimum((q - h) % 24, (h - q) % 24)
    return np.ones(24) if sig is None else np.exp(-0.5 * (dh / sig) ** 2)


def fit_predict_group(A, pen, R, tri, pri, hq_tri, hh_pri, rec, sig, lam, B=None):
    """Hour-local weighted ridge of one group.  A (n_all, k), R (len(tri), npix * 4) targets, B optional pixel block
    (n_all, npix, nb) solved jointly per pixel.  Returns the prediction (len(pri), npix * 4) (NaN where not scored).
    Row truncation exactly as t29: weight w = rec * k(hour); rows with w <= 1e-4 * max(w) are dropped (hours of day
    whose rows are all kept use the precomputed moments, partially kept hours are recomputed on the kept rows)."""
    shift = A[tri].mean(0)
    Ac = A - shift
    At = Ac[tri]
    k, m = A.shape[1], R.shape[1]
    if B is not None:
        npix, nb = B.shape[1:]
        Bc = B - B[tri].mean(0)
        Bt = Bc[tri]
        R3 = R.reshape(len(tri), npix, 4)

    def sums(ix):
        w = rec[ix]
        a = At[ix]
        aw = a * w[:, None]
        out = [w.sum(), aw.sum(0), aw.T @ a, aw.T @ R[ix], w @ R[ix]]
        if B is not None:
            b = Bt[ix]
            out += [np.einsum("r,rpi->pi", w, b), np.einsum("r,rpi,rpj->pij", w, b, b),
                    (aw.T @ b.reshape(len(ix), -1)).reshape(k, npix, nb), np.einsum("r,rpi,rpv->piv", w, b, R3[ix])]
        return out

    rows_q = [np.flatnonzero(hq_tri == q) for q in range(24)]
    full = [sums(ix) if len(ix) else None for ix in rows_q]
    P = np.full((len(pri), m), np.nan)
    for h in SCORED:
        pm = np.flatnonzero(hh_pri == h)
        if not len(pm):
            continue
        kq = _hour_k(sig, h)
        thr = 1e-4 * max((rec[ix] * kq[q]).max() for q, ix in enumerate(rows_q) if len(ix))
        tot = None
        for q, ix in enumerate(rows_q):
            if not len(ix):
                continue
            keep = rec[ix] * kq[q] > thr
            if not keep.any():
                continue
            part = full[q] if keep.all() else sums(ix[keep])
            tot = [kq[q] * x for x in part] if tot is None else [t + kq[q] * x for t, x in zip(tot, part)]
        sw = tot[0]
        mu = tot[1] / sw
        C = tot[2] / sw - np.outer(mu, mu)
        sd = np.sqrt(np.maximum(np.diag(C), 0)) + 1e-6
        rm = tot[4] / sw
        XR = (tot[3] / sw - np.outer(mu, rm)) / sd[:, None]
        Gz = C / np.outer(sd, sd) + np.diag(lam * pen)
        Za = (Ac[pri[pm]] - mu) / sd
        if B is None:
            coef = np.linalg.solve(Gz, XR)
            P[pm] = Za @ coef + rm
            continue
        muB = tot[5] / sw                                                       # (npix, nb)
        CB = tot[6] / sw - np.einsum("pi,pj->pij", muB, muB)
        sdB = np.sqrt(np.maximum(np.einsum("pii->pi", CB), 0)) + 1e-6
        CAB = tot[7] / sw - np.einsum("i,pj->ipj", mu, muB)
        H = CAB / sd[:, None, None] / sdB[None]                                 # (k, npix, nb)
        Kp = CB / sdB[:, :, None] / sdB[:, None, :] + lam * np.eye(nb)[None]
        R3m = rm.reshape(npix, 4)
        YB = (tot[8] / sw - np.einsum("pi,pv->piv", muB, R3m)) / sdB[..., None]
        sol = np.linalg.solve(Gz, np.c_[XR, H.reshape(k, -1)])
        beta0 = sol[:, :m].reshape(k, npix, 4)
        GH = sol[:, m:].reshape(k, npix, nb)
        Sp = Kp - np.einsum("kpi,kpj->pij", H, GH)
        rhs = YB - np.einsum("kpi,kpv->piv", H, beta0)
        gam = np.linalg.solve(Sp, rhs)                                          # (npix, nb, 4)
        Zb = (Bc[pri[pm]] - muB) / sdB                                          # (n, npix, nb)
        pred = np.einsum("nk,kpv->npv", Za, beta0) + np.einsum("npi,piv->npv", Zb - np.einsum("nk,kpi->npi", Za, GH), gam)
        P[pm] = (pred + R3m).reshape(len(pm), m)
    return P


def member(ctx, tri, pri, **kw):
    """One T37 member fitted on rows tri (training rows), predicting rows pri -> (len(pri), 70, 35, 4) float32,
    RH clipped, NaN at unscored hours."""
    cfg = dict(DEF, **kw)
    assert tri.max() < ctx.ntr, "fit rows must be training rows"
    rec = np.ones(len(tri)) if cfg["tau"] is None else np.exp(-(ctx.tsd[tri].max() - ctx.tsd[tri]) / cfg["tau"])
    kind = cfg["rh"]
    out = np.full((len(pri), 2450, 4), np.nan)
    for g in ctx.groups:
        A, pen, pix = ctx.design(g, cfg)
        Y = ctx.Yf[np.ix_(tri, pix)].astype(np.float64)
        Gp = ctx.G[:, pix].astype(np.float64)
        if kind is not None:                                                    # humidity in Td / e space
            Y = Y.copy()
            Y[..., 0] = rh_to(kind, Y[..., 0], Y[..., 1])
            Gp = Gp.copy()
            Gp[..., 0] = rh_to(kind, Gp[..., 0], Gp[..., 1])
        R = (Y - Gp[tri]).reshape(len(tri), -1)
        B = ctx.pixel_block(pix) if cfg["wind"] == "p" else None
        P = fit_predict_group(A, pen, R, tri, pri, ctx.hh[tri], ctx.hh[pri], rec, cfg["sig"], cfg["lam"], B)
        P = P.reshape(len(pri), len(pix), 4) + Gp[pri]
        if kind is not None:
            P[..., 0] = to_rh(kind, P[..., 0], P[..., 1])
        out[:, pix] = P
    out = out.reshape(len(pri), 70, 35, 4).astype(np.float32)
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    return out


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True, choices=["V1", "VM", "full"])
    ap.add_argument("--members", nargs="*", default=list(MEMBERS))
    ap.add_argument("--out-dir", default=os.path.join(OUT, "t37"))
    ap.add_argument("--check", action="store_true", help="reproduce t29 HLb and HLd_tau30 on the fold")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rep_path = f"{a.out_dir}/zoo37_{a.fold}{'_check' if a.check else ''}{a.tag}.json"
    assert not os.path.exists(rep_path), f"{rep_path} exists"
    t0 = time.time()
    ctx = Context37()
    tri, pri = ctx.rows(a.fold)
    ms = np.isin(ctx.hh[pri], SCORED)
    rep = {"fold": a.fold, "n_fit": int(len(tri)), "n_pred": int(len(pri)), "n_scored": int(ms.sum()),
           "threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}, "members": {}}
    print(f"context {time.time() - t0:.0f}s rss {rss_mb():.0f} MB", flush=True)
    todo = CHECK if a.check else {n: MEMBERS[n] for n in a.members}
    for n, c in todo.items():
        t1 = time.time()
        P = member(ctx, tri, pri, **c)
        assert np.isfinite(P[ms]).all(), n
        r = {"seconds": round(time.time() - t1, 1), "config": dict(DEF, **c),
             "means_scored": P[ms].mean((0, 1, 2)).round(4).tolist()}
        if a.check:
            ref = np.load(f"{OUT}/t29/m_{n}_{a.fold}.npy")
            r["vs_t29"] = Z29.compare(P, ref, ms)
        else:
            f = f"{a.out_dir}/m_{n}_{a.fold}{a.tag}.npy"
            assert not os.path.exists(f), f
            np.save(f, P[ms].astype(np.float16))
        rep["members"][n] = r
        print(n, json.dumps({k: v for k, v in r.items() if k != "config"}), f"rss {rss_mb():.0f} MB", flush=True)
        del P
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    rep["max_rss_mb"] = round(rss_mb())
    json.dump(rep, open(rep_path, "w"), indent=1, default=str)
    print(f"done {rep['minutes']} min, max RSS {rep['max_rss_mb']} MB", flush=True)
