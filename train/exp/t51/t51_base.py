"""T51: causal (expanding-window) GLtau30 ridge base at ALL 24 hours, the target offset of compactnet.py.

GLtau30 = the global-slope grouped ridge of train/exp/t29/zoo.py (ZOO["GLtau30"]: 3x3 GFS cells x 4 vars x lags
-2..2 + 3 hour harmonics, recency tau 30 d, lam 0.03).  zoo.member predicts only the scored hours; GLtau30 has one fit
for every hour, so `gl_all` below is zoo.member's sig=None path with the prediction mask widened to every hour
(same features, weights, standardisation, solve, RH clip).  On the scored hours it equals zoo.member (checked by
`check_t51.py base`).

Blocks (pre-registered, T51): the context's training days in time order; block 0 = the first FIRST_DAYS (14) days,
the remaining days in contiguous blocks of about BLOCK_DAYS (14) days (np.array_split into ceil(rest / 14)).
  block b >= 1 : GLtau30 fitted ONLY on blocks 0..b-1 (strictly earlier days) predicts block b's rows, all hours
  block 0      : no causal base exists -> NaN (compactnet.py drops these rows from the loss; they stay lag inputs)
  every other row (the held-out month, later months, the test): GLtau30 fitted on ALL the context's training rows
Recency weights are relative to each fit's last fitting time (zoo.member), so every block's base is a forward
extrapolation, like the held-out month.  No fit ever sees the WRF of a row it predicts.

Output: <out>/glbase_<ctx>.npy  float32 (N_train + N_test, 70, 35, 4) = base - gfs_to_wrf(X), NaN on block 0;
        <out>/glbase_<ctx>.json blocks, per-block causal scores (scored hours), held-out score, minutes.
  OPENBLAS_NUM_THREADS=2 python train/exp/t51/t51_base.py --ctx V1 --out out/t51
"""
import argparse, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "t29"), os.path.join(HERE, "..", "..")]
import numpy as np
import zoo
from common import splits, score

TAG = {"V1": "v1", "VM": "vm", "full": "full"}
FIRST_DAYS, BLOCK_DAYS = 14, 14
GL = zoo.ZOO["GLtau30"]                      # dict(lam=0.03, tau=30.)


def causal_blocks(ttr, name, first=FIRST_DAYS, size=BLOCK_DAYS):
    """(training-row mask, block id per training row (-1 elsewhere), [[first day, last day, rows]])."""
    trm = np.ones(len(ttr), bool) if name == "full" else splits(ttr)[name][0]
    days = np.array([s[:8] for s in ttr])
    ud = np.unique(days[trm])
    chunks = [ud[:first]] + list(np.array_split(ud[first:], math.ceil((len(ud) - first) / size)))
    blk = np.full(len(ttr), -1, np.int64)
    for b, ch in enumerate(chunks):
        blk[trm & np.isin(days, ch)] = b
    info = [[str(ch[0]), str(ch[-1]), int((blk == b).sum())] for b, ch in enumerate(chunks)]
    return trm, blk, info


def fits_of(N, trm, blk):
    """[(fit rows, predicted rows)]: block b <- blocks < b (b >= 1); last: all training rows -> every other row."""
    tr_rows = np.flatnonzero(trm)
    out = [(tr_rows[blk[tr_rows] < b], tr_rows[blk[tr_rows] == b]) for b in range(1, blk.max() + 1)]
    out.append((tr_rows, np.setdiff1d(np.arange(N), tr_rows)))
    return out


def gl_all(ctx, tri, pri, lags=(-2, -1, 0, 1, 2), ns=3, tau=GL["tau"], lam=GL["lam"]):
    """zoo.member(sig=None) predicting EVERY hour of `pri` (zoo.member masks to the scored hours)."""
    assert tri.max() < ctx.ntr, "fit rows must be training rows"
    li = ctx.lag_rows(lags)
    P = ctx.G[pri].copy()
    w = np.exp(-(ctx.tsd[tri].max() - ctx.tsd[tri]) / tau)
    off = range(-(ns // 2), ns // 2 + 1)
    sel = w > 1e-4 * w.max()
    for g in ctx.groups:
        pix = np.flatnonzero(ctx.gid == g)
        i0, j0 = ctx.PI[pix[0]], ctx.PJ[pix[0]]
        A = np.concatenate([ctx.X[li[:, l]][:, np.clip(i0 + di, 0, 16), np.clip(j0 + dj, 0, 12)]
                            for l in range(len(lags)) for di in off for dj in off], 1).astype(np.float64)
        A = np.c_[A, ctx.harm]
        Rt = (ctx.Yf[np.ix_(tri, pix)] - ctx.G[np.ix_(tri, pix)]).reshape(len(tri), -1).astype(np.float64)[sel]
        ww, At = w[sel], A[tri][sel]
        sw = ww.sum()
        mu = (ww[:, None] * At).sum(0) / sw
        sd = np.sqrt((ww[:, None] * (At - mu) ** 2).sum(0) / sw) + 1e-6
        Z = (At - mu) / sd
        rm = (ww[:, None] * Rt).sum(0) / sw
        Zw = Z * ww[:, None]
        coef = np.linalg.solve(Zw.T @ Z + lam * sw * np.eye(Z.shape[1]), Zw.T @ (Rt - rm))
        P[:, pix] += (((A[pri] - mu) / sd) @ coef + rm).reshape(len(pri), len(pix), 4)
    P = P.reshape(len(pri), 70, 35, 4)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def build(ctx, name, log=print):
    """Residual base (N, 70, 35, 4) float32 = causal GLtau30 - G (NaN on block 0) and the report."""
    d, N = ctx.d, len(ctx.t)
    trm, blk, binfo = causal_blocks(d["ttr"], name)
    fits = fits_of(N, trm, blk)
    for fi, (tri, pri) in enumerate(fits[:-1]):                       # causality: fit days < predicted days
        assert ctx.t[tri].astype(np.int64).max() < ctx.t[pri].astype(np.int64).min(), fi
    R = np.full((N, 70, 35, 4), np.nan, np.float32)
    rep = {"ctx": name, "first_days": FIRST_DAYS, "block_days": BLOCK_DAYS, "blocks_first_last_day_rows": binfo,
           "n_train_rows": int(trm.sum()), "n_block0_rows": int((blk == 0).sum()), "fits": {}}
    sc = ctx.hh % 3 == 0
    for fi, (tri, pri) in enumerate(fits):
        t0 = time.time()
        P = gl_all(ctx, tri, pri)
        R[pri] = P - ctx.G[pri].reshape(-1, 70, 35, 4)
        key = f"block{fi + 1}" if fi < len(fits) - 1 else "final"
        ev = pri[(pri < ctx.ntr) & sc[pri]]
        if fi == len(fits) - 1 and name != "full":
            ev = np.intersect1d(ev, np.flatnonzero(splits(d["ttr"])[name][1]))
        ent = {"n_fit": int(len(tri)), "n_pred": int(len(pri)), "seconds": round(time.time() - t0, 1)}
        if len(ev):
            s, r = score(P[np.searchsorted(pri, ev)], d["Ytr"][ev])
            ent.update(score_scored=s, rmse_scored={k: float(v) for k, v in r.items()},
                       gfs_score_scored=score(ctx.G[ev].reshape(-1, 70, 35, 4), d["Ytr"][ev])[0])
        rep["fits"][key] = ent
        log(f"{name} {key} {json.dumps(ent)}")
    tr_rows = np.flatnonzero(trm)
    assert np.isnan(R[tr_rows[blk[tr_rows] == 0]]).all() and np.isfinite(R[tr_rows[blk[tr_rows] > 0]]).all()
    assert np.isfinite(R[np.setdiff1d(np.arange(N), tr_rows)]).all()
    return R, rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", required=True, choices=["V1", "VM", "full"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    npy, js = f"{a.out}/glbase_{TAG[a.ctx]}.npy", f"{a.out}/glbase_{TAG[a.ctx]}.json"
    assert not os.path.exists(npy), f"{npy} exists"
    ctx = zoo.Context()
    R, rep = build(ctx, a.ctx, log=lambda s: print(s, flush=True))
    np.save(npy, R)
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    rep["max_rss_mb"] = round(zoo.rss_mb())
    json.dump(rep, open(js, "w"), indent=1, default=float)
    print("BASEDONE", json.dumps({k: rep[k] for k in ("ctx", "blocks_first_last_day_rows", "minutes")}), flush=True)
