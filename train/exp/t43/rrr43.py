"""T43c: hour-local supervised reduced-rank regression (RRR) member from the full 17x13 GFS grid (Gemini Neon lever 8b).

For every scored hour h in 03..21 UTC (00 UTC is left to zoo5 / the 00 UTC model):
  rows     : fitting rows with weight w = exp(-0.5 (|hour - h| / 1.5)^2) * exp(-age / 45 d) (NON-circular hour
             distance; 00 UTC cold-start rows excluded as in T43a a1; age vs the last fitting time); rows below
             1e-4 of the maximum weight dropped (as the zoo)
  features : the 4 raw GFS variables on the whole 17 x 13 grid at lags -1, 0, +1 (2,652 columns, lags per period as
             common.lag_index), standardised with the weighted mean / sd (+1e-6)
  target   : (Y - gfs_to_wrf(X)) / C_v at all 2,450 pixels x 4 variables jointly (9,800 columns; scaled by the metric
             normalisers so the rank truncation is metric-aligned), weighted-mean centred (unpenalised intercept)
  fit      : weighted ridge B = (Z' W Z + lam sum(w) I)^-1 Z' W R, solved in the dual (n_rows x n_rows, float64), then
             rank-r truncation B_r = B V_r V_r' with V_r the top-r right singular vectors of the weighted fitted values
             W^1/2 Z B (classical RRR on top of the ridge); r in {15, 25, 40}
  lambda   : for every r, chosen on an expanding-window inner split INSIDE the fold's training rows: fit on the rows
             before the last calendar month of the fold's training period, score the member alone (official metric,
             hours 03..21) on that month; grid LAMS. The held-out month is never used. Then refit on all of the fold's
             training rows with the chosen lambda.
  output   : G + C_v (rm + Z_new B_r), RH clipped to [0, 100]

  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python train/exp/t43/rrr43.py --fold V1|VM|full
  Saves out/t43/rrr43_<fold>.npz (key 'r<r>' = predictions at the scored prediction rows other than 00 UTC, float16
  for V1 / VM, float32 for full; 'rows' = their indices in the prediction rows) and rrr43_<fold>.json.
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "t29"), os.path.join(HERE, "..", "..")]
import numpy as np
import pandas as pd
import zoo as Z
from common import C as CNORM

OUT = os.path.normpath(os.path.join(HERE, "..", "out"))
NON0 = tuple(h for h in Z.SCORED if h != 0)
RANKS = (15, 25, 40)
LAMS = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
SIG, TAU, LAGS = 1.5, 45.0, (-1, 0, 1)
CS = np.tile(CNORM, 2450)                                    # column scale of the flattened (pixel, var) target


def design(ctx):
    li = ctx.lag_rows(LAGS)
    n = len(ctx.t)
    return np.concatenate([ctx.X[li[:, l]].reshape(n, -1) for l in range(len(LAGS))], 1)   # (n, 2652) float32


def fit_predict(ctx, A, tri, pri, h, lams, ranks):
    """{(lam, r): (n_pred_h, 9800) float64 residual prediction in physical units} for prediction rows pri at hour h."""
    htr = ctx.hh[tri]
    rec = np.exp(-(ctx.tsd[tri].max() - ctx.tsd[tri]) / TAU)
    w = rec * np.exp(-0.5 * (np.abs(htr - h) / SIG) ** 2) * (htr != 0)
    sel = w > 1e-4 * w.max()
    ww, rows = w[sel], tri[sel]
    sw = ww.sum()
    At = A[rows].astype(np.float64)
    mu = (ww[:, None] * At).sum(0) / sw
    sd = np.sqrt((ww[:, None] * (At - mu) ** 2).sum(0) / sw) + 1e-6
    sq = np.sqrt(ww)[:, None]
    Zw = (At - mu) / sd * sq
    del At
    R = ((ctx.Yf[rows] - ctx.G[rows]).reshape(len(rows), -1) / CS).astype(np.float64)
    rm = (ww[:, None] * R).sum(0) / sw
    Rw = (R - rm) * sq
    del R
    K = Zw @ Zw.T
    s, U = np.linalg.eigh(K)
    s = np.clip(s, 0, None)
    Mt = U.T @ Rw                                                        # (n, 9800)
    del Rw
    Qm = Mt @ Mt.T
    pm = pri[ctx.hh[pri] == h]
    Kn = ((A[pm].astype(np.float64) - mu) / sd) @ Zw.T                   # (n_new, n)
    KnU = Kn @ U
    out = {}
    for lam in lams:
        L = lam * sw
        g = s / (s + L)
        ev, E = np.linalg.eigh(g[:, None] * Qm * g[None, :])
        top = np.argsort(ev)[::-1][:max(ranks)]
        sv = np.sqrt(np.clip(ev[top], 1e-300, None))
        V = ((g[:, None] * Mt).T @ E[:, top]) / sv                        # (9800, rmax) right singular vectors
        P = (KnU / (s + L)) @ Mt                                          # ridge prediction (n_new, 9800)
        PV = P @ V
        for r in ranks:
            out[(lam, r)] = (PV[:, :r] @ V[:, :r].T + rm) * CS
    return pm, out, int(sel.sum())


def last_month_split(ctx, tri):
    """Expanding-window inner split of the fold's training rows: (rows before the last calendar month, that month)."""
    ts = pd.to_datetime(ctx.t[tri], format="%Y%m%d%H")
    start = ts.max().to_period("M").start_time
    return tri[ts < start], tri[ts >= start], str(start.date())


def alone_sse(ctx, rows_by_h, preds, key):
    sse, n = np.zeros(4), 0
    for h in NON0:
        pm, P = rows_by_h[h], preds[h][key]
        Q = ctx.G[pm].reshape(len(pm), -1) + P
        Q = Q.reshape(len(pm), 2450, 4)
        Q[..., 0] = np.clip(Q[..., 0], 0, 100)
        sse += ((Q - ctx.Yf[pm]) ** 2).sum((0, 1))
        n += len(pm) * 2450
    r = np.sqrt(sse / n) / CNORM
    return float(1 - r.mean()), r.round(5).tolist()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True, choices=["V1", "VM", "full"])
    ap.add_argument("--out-dir", default=os.path.join(OUT, "t43"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    npz, rep_path = f"{a.out_dir}/rrr43_{a.fold}.npz", f"{a.out_dir}/rrr43_{a.fold}.json"
    assert not os.path.exists(npz) and not os.path.exists(rep_path), "outputs exist"
    t0 = time.time()
    ctx = Z.Context()
    A = design(ctx)
    tri, pri = ctx.rows(a.fold)
    itr, iva, month = last_month_split(ctx, tri)
    rep = {"fold": a.fold, "n_fit": int(len(tri)), "inner_fit_rows": int(len(itr)), "inner_val_from": month,
           "inner_val_rows": int(len(iva)), "lams": LAMS, "ranks": RANKS, "sig": SIG, "tau": TAU, "lags": LAGS,
           "n_features": int(A.shape[1]), "threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS",)},
           "n_fit_rows": {}, "inner": {}}
    # inner split: choose lambda per rank
    inner, irows = {}, {}
    for h in NON0:
        irows[h], inner[h], nf = fit_predict(ctx, A, itr, iva, h, LAMS, RANKS)
        print(f"{a.fold} inner h{h:02d} rows {nf} {time.time() - t0:.0f}s rss {Z.rss_mb():.0f} MB", flush=True)
    best = {}
    for r in RANKS:
        sc = {lam: alone_sse(ctx, irows, inner, (lam, r)) for lam in LAMS}
        rep["inner"][f"r{r}"] = {str(lam): v for lam, v in sc.items()}
        best[r] = max(LAMS, key=lambda lam: sc[lam][0])
    rep["lambda_chosen"] = {f"r{r}": best[r] for r in RANKS}
    rep["lambda_at_grid_edge"] = {f"r{r}": best[r] in (LAMS[0], LAMS[-1]) for r in RANKS}
    del inner
    print("inner:", json.dumps(rep["inner"]), "chosen", rep["lambda_chosen"], flush=True)
    # outer fit on all of the fold's training rows
    hp = ctx.hh[pri]
    rows = np.flatnonzero(np.isin(hp, NON0))
    dt = np.float32 if a.fold == "full" else np.float16
    out = {r: np.full((len(rows), 70, 35, 4), np.nan, np.float32) for r in RANKS}
    rpos = {p: k for k, p in enumerate(pri[rows])}
    for h in NON0:
        lams = sorted(set(best.values()))
        pm, P, nf = fit_predict(ctx, A, tri, pri, h, lams, RANKS)
        rep["n_fit_rows"][str(h)] = nf
        k = np.array([rpos[p] for p in pm])
        for r in RANKS:
            Q = (ctx.G[pm].reshape(len(pm), -1) + P[(best[r], r)]).reshape(len(pm), 70, 35, 4)
            Q[..., 0] = np.clip(Q[..., 0], 0, 100)
            out[r][k] = Q
        print(f"{a.fold} outer h{h:02d} rows {nf} {time.time() - t0:.0f}s rss {Z.rss_mb():.0f} MB", flush=True)
    for r in RANKS:
        assert np.isfinite(out[r]).all(), r
    if a.fold != "full":
        Yv = ctx.Yf[pri[rows]].reshape(len(rows), 70, 35, 4)
        rep["outer_alone_03_21"] = {}
        for r in RANKS:
            rr = np.sqrt(((out[r].astype(np.float64) - Yv) ** 2).mean((0, 1, 2))) / CNORM
            rep["outer_alone_03_21"][f"r{r}"] = {"score": float(1 - rr.mean()), "r": rr.round(5).tolist()}
        print("outer alone:", rep["outer_alone_03_21"], flush=True)
    np.savez(npz, rows=rows, **{f"r{r}": out[r].astype(dt) for r in RANKS})
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    rep["max_rss_mb"] = round(Z.rss_mb())
    json.dump(rep, open(rep_path, "w"), indent=1)
    print(f"done {rep['minutes']} min, max RSS {rep['max_rss_mb']} MB", flush=True)
