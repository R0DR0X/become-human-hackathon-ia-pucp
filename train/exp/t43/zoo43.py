"""T43a: hour-local ridge zoo without the 00 UTC cold start (Gemini triage L78 item 1; own module, t29 untouched).

The t29 zoo (train/exp/t29/zoo.py `member`) fits each scored hour h with Gaussian weights on the CIRCULAR hour distance,
so with sig 2 h the fits of 03 and 21 UTC give the 00 UTC cold-start frames weight 0.325 (and 01 UTC 0.135 at 21 UTC).
Here the fits of the scored hours 03..21 use the NON-circular distance |hour - h| and drop some fitting rows:

  a1 : rows at 00 UTC excluded            a2 : rows at 00 and 01 UTC excluded

Everything else is the t29 member (same groups, design, standardisation, penalty lam * sum(w) * I, float64 solve,
1e-4 weight threshold, recency exp(-age / tau), RH clip).  00 UTC predictions are NOT refitted: the evaluation and the
builder take them from the t29 members (the 00 UTC model overrides most of them anyway), so only 03..21 change.
GLtau30 (sig=None, one global fit) is not hour-local; zoo5 keeps the original.  As a diagnostic (`g1`, `g2`) GLtau30 is
also refitted without the 00 (00 + 01) UTC rows.

Sanity check built in: for sig <= 2 h the row threshold (w > 1e-4 max w) already drops the 00 UTC rows at h = 09, 12,
15 UTC and the 01 UTC rows at 12, 15 UTC, and the circular and non-circular distances select the same rows there, so
a1 == t29 at 09/12/15 and a2 == t29 at 12/15; the run compares those hours with out/t29/m_<member>_<fold>.npy.

  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python train/exp/t43/zoo43.py --fold V1|VM|full
     V1 / VM : fit on the fold's training rows, predict its validation rows
     full    : fit on all training rows, predict the test (also the original GLtau30, needed for zoo5 at 03..21)
  Saves out/t43/zoo43_<fold>.npz: for every member and mode, the predictions at the scored rows other than 00 UTC
  (float16 for V1 / VM, as t29 stored its members; float32 for full), plus the row indices; and zoo43_<fold>.json.
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "t29"), os.path.join(HERE, "..", "..")]
import numpy as np
import zoo as Z

OUT = os.path.normpath(os.path.join(HERE, "..", "out"))
HL = {k: v for k, v in Z.ZOO.items() if v.get("sig") is not None}       # the 6 hour-local members
GL = "GLtau30"
NON0 = tuple(h for h in Z.SCORED if h != 0)                              # 03 .. 21
EXCL = {"a1": (0,), "a2": (0, 1)}
CHECK_HOURS = {"a1": (9, 12, 15), "a2": (12, 15)}


def member43(ctx, tri, pri, modes, lags=(-2, -1, 0, 1, 2), ns=3, sig=None, tau=None, lam=0.03):
    """{mode: (len(pri), 70, 35, 4) float32} with NaN outside the predicted hours.

    modes: names in EXCL (a1, a2) -> fits of hours 03..21 without those rows and non-circular |hour - h|;
           'orig' -> the t29 weights (circular distance, all rows) at 03..21 (used for GLtau30 on the full data).
    sig=None: one global fit (recency weights only, 3 hour harmonics), rows filtered as the mode says, applied to
    the hours 03..21.
    """
    assert tri.max() < ctx.ntr, "fit rows must be training rows"
    li = ctx.lag_rows(lags)
    rec = np.ones(len(tri)) if tau is None else np.exp(-(ctx.tsd[tri].max() - ctx.tsd[tri]) / tau)
    off = range(-(ns // 2), ns // 2 + 1)
    htr, hpr = ctx.hh[tri], ctx.hh[pri]
    keep = {m: (np.ones(len(tri), bool) if m == "orig" else ~np.isin(htr, EXCL[m])) for m in modes}
    P = {m: ctx.G[pri].copy() for m in modes}
    done = np.zeros(len(pri), bool)
    nfit = {m: {} for m in modes}
    for g in ctx.groups:
        pix = np.flatnonzero(ctx.gid == g)
        i0, j0 = ctx.PI[pix[0]], ctx.PJ[pix[0]]
        A = np.concatenate([ctx.X[li[:, l]][:, np.clip(i0 + di, 0, 16), np.clip(j0 + dj, 0, 12)]
                            for l in range(len(lags)) for di in off for dj in off], 1).astype(np.float64)
        if sig is None:
            A = np.c_[A, ctx.harm]
        Atr = A[tri]
        Rt_all = (ctx.Yf[np.ix_(tri, pix)] - ctx.G[np.ix_(tri, pix)]).reshape(len(tri), -1).astype(np.float64)
        for h in ([None] if sig is None else NON0):
            pm = np.isin(hpr, NON0) if h is None else hpr == h
            if not pm.any():
                continue
            cache = []                                                   # identical weights -> one solve
            for m in modes:
                if h is None:
                    w = rec * keep[m]
                elif m == "orig":
                    dh = np.minimum((htr - h) % 24, (h - htr) % 24)
                    w = rec * np.exp(-0.5 * (dh / sig) ** 2)
                else:
                    w = rec * np.exp(-0.5 * (np.abs(htr - h) / sig) ** 2) * keep[m]
                sel = w > 1e-4 * w.max()
                hit = next((c for c in cache if np.array_equal(c[0], sel) and np.array_equal(c[1], w[sel])), None)
                if hit is None:
                    ww, At, Rt = w[sel], Atr[sel], Rt_all[sel]
                    sw = ww.sum()
                    mu = (ww[:, None] * At).sum(0) / sw
                    sd = np.sqrt((ww[:, None] * (At - mu) ** 2).sum(0) / sw) + 1e-6
                    Zs = (At - mu) / sd
                    rm = (ww[:, None] * Rt).sum(0) / sw
                    Zw = Zs * ww[:, None]
                    cf = np.linalg.solve(Zw.T @ Zs + lam * sw * np.eye(Zs.shape[1]), Zw.T @ (Rt - rm))
                    out = (((A[pri][pm] - mu) / sd) @ cf + rm).reshape(pm.sum(), len(pix), 4)
                    hit = (sel, w[sel], out)
                    cache.append(hit)
                P[m][np.ix_(np.flatnonzero(pm), pix)] += hit[2]
                nfit[m][str(h)] = int(sel.sum())
        done |= pm if sig is None else np.isin(hpr, NON0)
    res = {}
    for m in modes:
        Q = P[m].reshape(len(pri), 70, 35, 4)
        Q[~done] = np.nan
        Q[..., 0] = np.clip(Q[..., 0], 0, 100)
        res[m] = Q
    return res, nfit


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True, choices=["V1", "VM", "full"])
    ap.add_argument("--out-dir", default=os.path.join(OUT, "t43"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    npz, rep_path = f"{a.out_dir}/zoo43_{a.fold}.npz", f"{a.out_dir}/zoo43_{a.fold}.json"
    assert not os.path.exists(npz) and not os.path.exists(rep_path), "outputs exist"
    t0 = time.time()
    ctx = Z.Context()
    tri, pri = ctx.rows(a.fold)
    hp = ctx.hh[pri]
    rows = np.flatnonzero(np.isin(hp, NON0))                             # scored rows 03..21 (prediction order)
    dt = np.float32 if a.fold == "full" else np.float16
    save, rep = {"rows": rows}, {"fold": a.fold, "n_fit": int(len(tri)), "n_pred": int(len(pri)),
                                 "n_rows_saved": int(len(rows)), "seconds": {}, "n_fit_rows": {}, "check_vs_t29": {},
                                 "threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}}
    jobs = [(n, c, ("a1", "a2")) for n, c in HL.items()]
    jobs.append((GL, Z.ZOO[GL], ("a1", "a2", "orig") if a.fold == "full" else ("a1", "a2")))
    for n, c, modes in jobs:
        t1 = time.time()
        R, nfit = member43(ctx, tri, pri, modes, **c)
        rep["seconds"][n] = round(time.time() - t1, 1)
        rep["n_fit_rows"][n] = nfit
        for m, Q in R.items():
            tag = ("g" + m[1]) if (n == GL and m != "orig") else m
            assert np.isfinite(Q[rows]).all(), (n, m)
            save[f"{n}|{tag}"] = Q[rows].astype(dt)
        if a.fold != "full":
            ref = np.load(f"{OUT}/t29/m_{n}_{a.fold}.npy")
            for m, Q in R.items():
                if n == GL:
                    continue
                mk = np.isin(hp, CHECK_HOURS[m])
                d = np.abs(Q[mk].astype(np.float16).astype(np.float64) - ref[mk].astype(np.float64))
                rep["check_vs_t29"][f"{n}|{m}"] = {"hours": CHECK_HOURS[m],
                                                   "max_abs_after_f16": d.max((0, 1, 2)).round(6).tolist(),
                                                   "frac_equal": float((d == 0).mean())}
                d3 = np.abs(Q[hp == 3].astype(np.float64) - ref[hp == 3].astype(np.float64))
                rep["check_vs_t29"][f"{n}|{m}"]["mean_abs_change_03UTC"] = d3.mean((0, 1, 2)).round(5).tolist()
        print(f"{a.fold} {n} {rep['seconds'][n]}s rss {Z.rss_mb():.0f} MB", flush=True)
        del R
    np.savez(npz, **save)
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    rep["max_rss_mb"] = round(Z.rss_mb())
    json.dump(rep, open(rep_path, "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("seconds", "check_vs_t29", "minutes", "max_rss_mb")}, indent=1), flush=True)
