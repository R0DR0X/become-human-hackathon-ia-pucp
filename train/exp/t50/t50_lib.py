"""T50 shared code: the three CPU levers of L88 on top of the C17b analog (odd/tasks/model-iteration.md T50, S25).

Runs only inside private Kaggle CPU kernels (train/exp/t50/kaggle_t50.sh); this PC only edits and pushes.

Levers
  (a) RH as the doubly-censored-normal conditional mean on [0, 100] (Hemri 2020, Sigrist 2012):
        E[clip(Y*, 0, 100)], Y* ~ N(mu, sigma^2)  with  mu = the blend of UNCLIPPED members (no per-member pre-clip,
        00 UTC model unclipped too) and sigma(p, h) = k_h * s(p, h);  s = RMS of the causal (expanding-window)
        out-of-fold zoo5 RH residuals of the context's training rows (T45 zoo5base, blocks >= 1) per pixel x scored
        hour, Gaussian-smoothed (2 px), floored at 0.5;  two global scales: k0 at 00 UTC, k for 03-21 UTC, each
        chosen on a grid 0..2 (step 0.05; k = 0 is the hard clip) on data that is not the scored fold (V1 <- VM,
        VM <- V1, test <- V1 + VM).
  (b) Max-and-Smooth (Siegert et al., arXiv 2209.00477): the per-pixel ridge slopes of every zoo5 member are smoothed
        with a terrain-aware kernel  K(p, q) = exp(-0.5 (dist_pq / ell)^2) * exp(-0.5 (dz_pq / hz)^2)  over a win x win
        window, restricted to pixels of the same GFS group (they share the design matrix, so a slope means the same
        thing; across groups the stencil is shifted by one GFS cell), row-normalised; the slopes are smoothed in the
        standardised feature space; the local intercepts (weighted mean residual per pixel) are kept.
        Pre-registered grid SMOOTH (4 settings), chosen by minimax regret over the 5-day blocks of V1 + VM.
  (c) per-variable blend weights by minimax regret over the 5-day blocks of V1 + VM, then shrunk halfway (LAMBDA_C)
        toward the C17b weights; members [ens, zoo, LGBr, PFN, RFF] for RH and T, [ens, zoo, LGBr] for U and V
        (<= 5 active members); 00 UTC alphas fixed at the C17b (C13h) values.
        Da (T47) is excluded: it has no test prediction and would need GPU training.
"""
import glob, hashlib, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t29"), os.path.join(HERE, "..", "t25")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from common import C as CNORM, hours  # noqa: E402

SCORED = tuple(range(0, 24, 3))
Z5 = ["HLc5", "HLd_tau30", "HLg_lag6", "GLtau30", "HLf_lag0"]
# C17b (models/manifest.json "c17b"): per-variable weights on [ens, zoo5, LGBr] and the 00 UTC alphas (C13h)
W17 = np.array([[0.55, 0.45, 0.0], [0.40, 0.45, 0.15], [0.55, 0.30, 0.15], [0.55, 0.35, 0.10]])
ALPHA17 = np.array([0.561520130518012, 0.9739830364732989, 0.9718594292208196, 0.9602368633980283])
C17B_T41 = {"V1": 0.49442, "VM": 0.44690}            # t41_eval.json scores of the C17b analog (zoo members float16)
# (b) pre-registered smoothing grid (window in pixels, ell in pixels, hz in metres)
SMOOTH = {"b1": dict(win=5, ell=1.0, hz=100.0),
          "b2": dict(win=5, ell=2.0, hz=250.0),
          "b3": dict(win=7, ell=2.0, hz=150.0),
          "b4": dict(win=7, ell=3.0, hz=400.0)}
# T39 x5.py random-feature members (HLb design + 300 cosine features of the top 12 whitened PCs of the group design)
RFF = {"R1": dict(sig=2.0, lam=0.03, rff=(12, 300, 2.0, 0)),
       "R2": dict(sig=2.0, lam=0.03, tau=30., rff=(12, 300, 2.0, 1)),
       "R3": dict(sig=1.0, lam=0.03, rff=(12, 300, 3.0, 2))}
K_GRID = np.round(np.arange(0, 2.0001, 0.05), 2)
SIGMA_SMOOTH_PX, SIGMA_FLOOR = 2.0, 0.5
LAMBDA_C = 0.5
BAR, BAR_P5 = 0.001, 0.0


def rss_mb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_input(name, sha=None, root="/kaggle/input"):
    """Path of an attached input file; with sha, the first copy whose sha256 matches (else AssertionError)."""
    hits = sorted(glob.glob(f"{root}/**/{name}", recursive=True))
    assert hits, f"input {name} not found under {root}"
    if sha is None:
        return hits[0]
    for h in hits:
        if sha256(h) == sha:
            return h
    raise AssertionError(f"{name}: no copy with sha256 {sha[:12]} among {hits}")


# ---------------------------------------------------------------- (b) kernels and the zoo member with smoothing
def group_kernels(ctx, dem, setting):
    """{group id: (npix, npix) row-normalised kernel} for one SMOOTH setting (pixels of the same GFS group only)."""
    rr, cc = np.divmod(np.arange(2450), 35)
    z = dem.reshape(-1).astype(np.float64)
    h = setting["win"] // 2
    out = {}
    for g in ctx.groups:
        pix = np.flatnonzero(ctx.gid == g)
        dr = rr[pix][:, None] - rr[pix][None]
        dc = cc[pix][:, None] - cc[pix][None]
        dz = z[pix][:, None] - z[pix][None]
        K = np.exp(-0.5 * (dr ** 2 + dc ** 2) / setting["ell"] ** 2) * np.exp(-0.5 * (dz / setting["hz"]) ** 2)
        K *= (np.abs(dr) <= h) & (np.abs(dc) <= h)
        out[g] = K / K.sum(1, keepdims=True)
    return out


def rff_feat(npc, D, bw, seed):
    """T39 x5.py `mk`: append cos(PC @ W + b) of the top npc whitened PCs of the group design (fit rows)."""
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 1, (npc, D)) / (bw * np.sqrt(npc))
    b = rng.uniform(0, 2 * np.pi, D)

    def feat(A, tri):
        mu = A[tri].mean(0)
        sd = A[tri].std(0) + 1e-6
        Zs = (A - mu) / sd
        U, S, Vt = np.linalg.svd(Zs[tri], full_matrices=False)
        pc = Zs @ Vt[:npc].T / (S[:npc] / np.sqrt(len(tri)))
        return np.c_[A, np.cos(pc @ W + b)]
    return feat


def member50(ctx, tri, pri, lags=(-2, -1, 0, 1, 2), ns=3, sig=None, tau=None, lam=0.03, rff=None, kernels=None):
    """train/exp/t29/zoo.member (same design, weights, standardisation and solve) returning UNCLIPPED predictions for
    the unsmoothed slopes ("b0", equal to zoo.member before its RH clip) and for every smoothing setting in `kernels`
    ({name: {group: K}}).  rff = (npc, D, bw, seed) adds the T39 random features.  Only the scored rows of `pri` are
    returned: {name: (n_scored, 70, 35, 4) float32}."""
    assert tri.max() < ctx.ntr, "fit rows must be training rows"
    kernels = kernels or {}
    names = ["b0"] + list(kernels)
    li = ctx.lag_rows(lags)
    ps = pri[np.isin(ctx.hh[pri], SCORED)]
    G0 = ctx.G[ps]
    P = {n: G0.copy() for n in names}
    rec = np.ones(len(tri)) if tau is None else np.exp(-(ctx.tsd[tri].max() - ctx.tsd[tri]) / tau)
    off = range(-(ns // 2), ns // 2 + 1)
    feat = rff_feat(*rff) if rff is not None else None
    done = np.zeros(len(ps), bool)
    for g in ctx.groups:
        pix = np.flatnonzero(ctx.gid == g)
        i0, j0 = ctx.PI[pix[0]], ctx.PJ[pix[0]]
        A = np.concatenate([ctx.X[li[:, l]][:, np.clip(i0 + di, 0, 16), np.clip(j0 + dj, 0, 12)]
                            for l in range(len(lags)) for di in off for dj in off], 1).astype(np.float64)
        if sig is None:
            A = np.c_[A, ctx.harm]
        if feat is not None:
            A = feat(A, tri)
        Rt_all = (ctx.Yf[np.ix_(tri, pix)] - ctx.G[np.ix_(tri, pix)]).reshape(len(tri), -1).astype(np.float64)
        for h in ([None] if sig is None else SCORED):
            if h is None:
                w = rec
                pm = np.ones(len(ps), bool)
            else:
                dh = np.minimum((ctx.hh[tri] - h) % 24, (h - ctx.hh[tri]) % 24)
                w = rec * np.exp(-0.5 * (dh / sig) ** 2)
                pm = ctx.hh[ps] == h
            if not pm.any():
                continue
            sel = w > 1e-4 * w.max()
            ww, At, Rt = w[sel], A[tri][sel], Rt_all[sel]
            sw = ww.sum()
            mu = (ww[:, None] * At).sum(0) / sw
            sd = np.sqrt((ww[:, None] * (At - mu) ** 2).sum(0) / sw) + 1e-6
            Z = (At - mu) / sd
            rm = (ww[:, None] * Rt).sum(0) / sw
            Zw = Z * ww[:, None]
            coef = np.linalg.solve(Zw.T @ Z + lam * sw * np.eye(Z.shape[1]), Zw.T @ (Rt - rm))
            Zp = (A[ps][pm] - mu) / sd
            ip = np.flatnonzero(pm)
            for n in names:
                if n == "b0":
                    cf = coef
                else:                                   # smooth the slopes over pixels; intercepts rm stay local
                    K = kernels[n][g]
                    cf = np.einsum("pq,fqv->fpv", K, coef.reshape(len(coef), len(pix), 4)).reshape(len(coef), -1)
                P[n][np.ix_(ip, pix)] += (Zp @ cf + rm).reshape(len(ip), len(pix), 4)
            done |= pm
    assert done.all()
    return {n: v.reshape(len(ps), 70, 35, 4) for n, v in P.items()}


# ---------------------------------------------------------------- 00 UTC model without the RH clip
def predict_h00_raw(m, X, Xg):
    """train/exp/t25/h00.predict_h00 without the final RH clip."""
    import h00 as H
    out = []
    for v in range(4):
        B = (H.features(X, Xg, v, m["gi"], m["gj"], m["rh_phys"]) - m[f"mu{v}"]) / m[f"sd{v}"]
        out.append(m[f"ym{v}"] + np.einsum("nrci,rci->nrc", B, m[f"W{v}"]))
    return np.stack(out, -1).astype(np.float32)


# ---------------------------------------------------------------- (a) sigma and the censored mean
def sigma_from_base(npz_path, Ytr, G_all, ntr):
    """s (8, 70, 35): RMS per scored hour x pixel of the causal OOF zoo5 RH residuals (training rows, blocks >= 1),
    Gaussian-smoothed (SIGMA_SMOOTH_PX), floored at SIGMA_FLOOR.  G_all = interpolated GFS of train + test rows."""
    from scipy.ndimage import gaussian_filter
    z = np.load(npz_path)
    rows, D, blk, t = z["rows"], z["D"], z["blk"], z["t"].astype(str)
    m = (rows < ntr) & (blk >= 1)
    r = rows[m]
    e = Ytr[r][..., 0].astype(np.float64) - (G_all[r][..., 0].astype(np.float64) + D[m][..., 0].astype(np.float64))
    hh = hours(t[r])
    s = np.zeros((8, 70, 35))
    info = {}
    for b, h in enumerate(SCORED):
        q = np.sqrt((e[hh == h] ** 2).mean(0))
        s[b] = np.maximum(gaussian_filter(q, SIGMA_SMOOTH_PX, mode="nearest"), SIGMA_FLOOR)
        info[h] = {"n_rows": int((hh == h).sum()), "mean_raw": float(q.mean()), "mean_smoothed": float(s[b].mean())}
    return s, info


def cmean(mu, sig, lo=0.0, hi=100.0):
    """E[clip(Y, lo, hi)] for Y ~ N(mu, sig^2) (elementwise, float64); sig <= 0 -> hard clip."""
    from scipy.special import ndtr
    mu = np.asarray(mu, np.float64)
    sig = np.broadcast_to(np.asarray(sig, np.float64), mu.shape)
    out = np.clip(mu, lo, hi)
    ok = sig > 0
    if ok.any():
        m, s = mu[ok], sig[ok]
        a, b = (lo - m) / s, (hi - m) / s
        pa, pb = ndtr(a), ndtr(b)
        fa, fb = np.exp(-0.5 * a * a) / np.sqrt(2 * np.pi), np.exp(-0.5 * b * b) / np.sqrt(2 * np.pi)
        out[ok] = lo * pa + hi * (1 - pb) + m * (pb - pa) + s * (fa - fb)
    return out


def hour_index(t):
    return hours(t) // 3


def censor_rh(Q, s, t, k, k0):
    """Replace RH of Q (scored rows) by the censored mean with sigma = k * s (03-21 UTC) or k0 * s (00 UTC)."""
    hb = hour_index(t)
    sig = s[hb] * np.where(hb == 0, k0, k)[:, None, None]
    Q = Q.copy()
    Q[..., 0] = cmean(Q[..., 0], sig).astype(np.float32)
    return Q


def fit_k(mus, Ys, ss, ts):
    """(k, k0) minimising the RH SSE of the censored mean, pooled over the given contexts; grid K_GRID."""
    out = {}
    for name, sel in (("k", lambda hb: hb != 0), ("k0", lambda hb: hb == 0)):
        sse = np.zeros(len(K_GRID))
        for mu, Y, s, t in zip(mus, Ys, ss, ts):
            hb = hour_index(t)
            m = sel(hb)
            mm, yy, sg = mu[m][..., 0].astype(np.float64), Y[m][..., 0].astype(np.float64), s[hb[m]]
            for i, k in enumerate(K_GRID):
                sse[i] += ((cmean(mm, k * sg) - yy) ** 2).sum()
        out[name] = float(K_GRID[sse.argmin()])
        out[name + "_sse_rel_to_clip"] = float(sse.min() / sse[0])
    return out["k"], out["k0"], out


# ---------------------------------------------------------------- scoring
def day_sse(Q, Y, t):
    """Per-day SSE (D, 4) and pixel-value counts (D,) over the given (scored) rows; days sorted."""
    day = np.array([s[:8] for s in t])
    days = sorted(set(day))
    sse = np.zeros((len(days), 4))
    nd = np.zeros(len(days))
    for i, dd in enumerate(days):
        m = day == dd
        e = Q[m].astype(np.float64) - Y[m].astype(np.float64)
        sse[i] = (e ** 2).sum((0, 1, 2))
        nd[i] = m.sum() * 2450
    return sse, nd, days


def score_of(sse, nd):
    r = np.sqrt(sse.sum(0) / nd.sum()) / CNORM
    return float(1 - r.mean()), r


def blocks5(days):
    """5-day blocks of a fold's days in time order; a tail shorter than 3 days joins the previous block."""
    idx = [list(range(a, min(a + 5, len(days)))) for a in range(0, len(days), 5)]
    if len(idx) > 1 and len(idx[-1]) < 3:
        idx[-2] += idx.pop()
    return [np.array(i) for i in idx]


def materialize(Ps, H0, W, alpha, t):
    """Blend (scored rows): W (4, M) per-variable member weights; at 00 UTC alpha_v * H0 + (1 - alpha_v) * blend."""
    W = np.asarray(W, np.float32)
    B = sum(Ps[i] * W[:, i] for i in range(len(Ps)) if np.any(W[:, i]))
    m0 = hours(t) == 0
    a = np.asarray(alpha, np.float32)
    Q = B.copy()
    Q[m0] = a * H0[m0] + (1 - a) * B[m0]
    return Q


# ---------------------------------------------------------------- (c) minimax-regret weights
def simplex(M, step):
    import itertools
    g = np.round(np.arange(0, 1 + 1e-9, step), 10)
    pts = [w for w in itertools.product(g, repeat=M - 1) if sum(w) <= 1 + 1e-9]
    return np.clip(np.array([[1 - sum(w)] + list(w) for w in pts]), 0, 1)


def block_grams(st, day_idx, v, M):
    """(G over hours 03-21 restricted to the M members, G at 00 UTC incl. the model slot, n) for a set of days."""
    G = st["G"][day_idx]
    return G[:, 1:, v, :M, :M].sum((0, 1)), G[:, 0, v].sum(0), float(st["n"][day_idx].sum())


def fit_minimax(blocks, active, alpha, prior, lam=LAMBDA_C):
    """Per variable: weights on the simplex of the active members minimising the maximum over blocks of the regret
    r_b(w) - min_w' r_b(w') (r = RMSE / C_v), then (1 - lam) * w_minimax + lam * prior.
    blocks: list of (stats, day indices); active: {v: list of member indices}; prior (4, M).  Returns W (4, M), info."""
    M = prior.shape[1]
    W = np.zeros((4, M))
    info = {}
    for v in range(4):
        act = active[v]
        grid = simplex(len(act), 0.01 if len(act) <= 3 else 0.05)
        full = np.zeros((len(grid), M))
        full[:, act] = grid
        a = alpha[v]
        R = []
        for st, di in blocks:
            Go, G0, n = block_grams(st, di, v, M)
            c0 = np.c_[(1 - a) * full, np.full(len(full), a)]
            sse = np.einsum("pi,ij,pj->p", full, Go, full) + np.einsum("pi,ij,pj->p", c0, G0, c0)
            R.append(np.sqrt(np.maximum(sse, 0) / n) / CNORM[v])
        R = np.array(R)                                                     # (B, P)
        reg = (R - R.min(1, keepdims=True)).max(0)
        k = int(reg.argmin())
        W[v] = (1 - lam) * full[k] + lam * prior[v]
        info[v] = {"w_minimax": full[k].round(3).tolist(), "max_regret": float(reg[k]),
                   "max_regret_prior": float((R - R.min(1, keepdims=True)).max(0)[
                       int(np.abs(full - prior[v]).sum(1).argmin())])}
    return W, info


def boot(sa, sb, nd):
    import fitter as F
    return F.paired_day_bootstrap(sa, sb, nd, k=10, draws=10000, seed=0)
