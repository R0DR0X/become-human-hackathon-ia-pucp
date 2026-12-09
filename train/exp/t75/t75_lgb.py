"""T75: hour-local LightGBM member LGBh (odd/tasks/model-iteration.md T75, S37; rules in train/exp/t75/PREREG.md).

One booster per scored hour h in 03..21 UTC and per variable (T, U, V; RH's LGBr weight in C19 is 0):
  rows      training (hour, pixel) rows with |hour - h| <= 2 (non-circular), 00 UTC rows excluded, all pixels
  weight    exp(-0.5 (dh / 1.5)^2)
  target    Y - (G + b): G = bilinear GFS lag 0, b = hour x pixel mean of Y - G over the context's training rows
  features  t22b_lgb.py (LGBr) set with lags -2..+2 and without the FBn3 ridge columns: bilinear GFS (20), raw 3x3
            GFS cells (180), hour, static terrain (8), wind speed/dir (3), bias b (4) = 216
  fitting   LGBr hyperparameters and scheme: inner fit up to (last training time - 12 days), early stopping (100) on
            the rows at hour h in the last 12 days, refit on all window rows with max(best_iter, 20) rounds; seed 0
Contexts: V1 (predict June), VM (predict May), full (predict the test).  Predictions only at hour h rows.

  python train/exp/t75/t75_lgb.py --ctx V1 --hours 3 6 9 12 --part a --out OUT [--smoke]
Writes OUT/LGBh_<ctx>_<part>.npz (t: times, P: (n, 70, 35, 3) float16 = T, U, V member values at those rows) and
OUT/LGBh_<ctx>_<part>.json (best_iter, inner-ES RMSE, top gains, minutes); full context also saves the boosters.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from common import load, splits, hours, gfs_to_wrf, lag_index, interp_matrix, VARS
import lightgbm as lgb

p = argparse.ArgumentParser()
p.add_argument("--ctx", required=True, choices=["V1", "VM", "full"])
p.add_argument("--hours", type=int, nargs="+", default=[3, 6, 9, 12, 15, 18, 21])
p.add_argument("--vars", nargs="+", default=["T", "U", "V"])
p.add_argument("--part", default="all")
p.add_argument("--sigma", type=float, default=1.5)
p.add_argument("--half", type=int, default=2)
p.add_argument("--es-days", type=int, default=12)
p.add_argument("--rounds", type=int, default=2000)
p.add_argument("--lr", type=float, default=0.06)
p.add_argument("--leaves", type=int, default=127)
p.add_argument("--min-leaf", type=int, default=400)
p.add_argument("--threads", type=int, default=os.cpu_count())
p.add_argument("--seed", type=int, default=0)
p.add_argument("--smoke", action="store_true", help="plumbing test: 30k rows per window, 30 rounds")
p.add_argument("--out", default="out")
a = p.parse_args()
assert all(h % 3 == 0 and 3 <= h <= 21 for h in a.hours), a.hours
assert set(a.vars) <= {"T", "U", "V"}, a.vars
t0 = time.time()
os.makedirs(a.out, exist_ok=True)
TAG = {"V1": "v1", "VM": "vm", "full": "full"}[a.ctx]
log = lambda *s: print(f"[{(time.time() - t0) / 60:6.1f} min]", *s, flush=True)
VI = [VARS.index(v) for v in a.vars]

d = load()
Xall = np.concatenate([d["Xtr"], d["Xte"]])
tall = np.concatenate([d["ttr"], d["tte"]])
ntr, N = len(d["ttr"]), len(tall)
NP = 70 * 35
G = gfs_to_wrf(Xall, d).reshape(N, NP, 4)
Y = d["Ytr"].reshape(ntr, NP, 4)
LAGS = [-2, -1, 0, 1, 2]
idx = np.concatenate([lag_index(d["ttr"], LAGS), lag_index(d["tte"], LAGS) + ntr])
hall = hours(tall)

# static terrain: identical construction to train/exp/t22b/t22b_lgb.py
dem = d["dem"].astype(np.float64)
gi = np.abs(d["wlat"][:, None] - d["glat"][None]).argmin(1)
gj = np.abs(d["wlon"][:, None] - d["glon"][None]).argmin(1)
box = np.full((len(d["glat"]), len(d["glon"])), np.nan)
for i in np.unique(gi):
    for j in np.unique(gj):
        m = (gi[:, None] == i) & (gj[None, :] == j)
        if m.any():
            box[i, j] = dem[m].mean()
ok = np.argwhere(~np.isnan(box))
for i, j in np.argwhere(np.isnan(box)):
    k = ok[np.abs(ok - [i, j]).sum(1).argmin()]; box[i, j] = box[k[0], k[1]]
hdiff = dem - (interp_matrix(d["glat"], d["glon"], d["wlat"], d["wlon"]) @ box.ravel()).reshape(dem.shape)
gy, gx = np.gradient(dem, 3000.0)
aspect = np.arctan2(-gx, -gy)
LAT, LON = np.meshgrid(d["wlat"], d["wlon"], indexing="ij")
static = np.stack([dem, hdiff, LAT, LON, np.arctan(np.hypot(gx, gy)), np.sin(aspect), np.cos(aspect),
                   dem - gaussian_filter(dem, 1.7)], -1).reshape(NP, -1).astype(np.float32)
PI, PJ = np.meshgrid(gi, gj, indexing="ij")
PI, PJ = PI.ravel(), PJ.ravel()
OFF = (-1, 0, 1)

if a.ctx == "full":
    tr = np.ones(ntr, bool)
    pred_rows = np.arange(ntr, N)
else:
    tr, va = splits(d["ttr"])[a.ctx]
    pred_rows = np.flatnonzero(va)
tr_rows = np.flatnonzero(tr)
htr = hall[:ntr]
bias = np.zeros((24, NP, 4), np.float32)                      # hour x pixel mean of Y - G, context training rows
for h in range(24):
    r = tr_rows[htr[tr_rows] == h]
    bias[h] = (Y[r] - G[r]).mean(0)
ts = pd.to_datetime(d["ttr"], format="%Y%m%d%H")
cut = ts[tr_rows].max() - pd.Timedelta(days=a.es_days)
before_cut = np.asarray(ts <= cut)                            # per training row
LN = ("m2", "m1", "0", "p1", "p2")
names = [f"g{l}_{v}" for l in LN for v in VARS]
names += [f"n{l}_{di + 1}{dj + 1}_{v}" for l in LN for di in OFF for dj in OFF for v in VARS]
names += ["hour", "dem", "hdiff", "lat", "lon", "slope", "asp_sin", "asp_cos", "tpi", "spd", "dir_sin", "dir_cos"]
names += [f"bias_{v}" for v in VARS]
assert len(names) == 216


def feats(si, pi):
    """(n, 216) float32 for (row, pixel) pairs; si index the concatenated train+test rows."""
    out = np.empty((len(si), len(names)), np.float32)
    c = 0
    for j in range(len(LAGS)):
        out[:, c:c + 4] = G[idx[si, j], pi]; c += 4
    for j in range(len(LAGS)):
        Xl = idx[si, j]
        for di in OFF:
            for dj in OFF:
                out[:, c:c + 4] = Xall[Xl, np.clip(PI[pi] + di, 0, 16), np.clip(PJ[pi] + dj, 0, 12)]; c += 4
    out[:, c] = hall[si]; c += 1
    out[:, c:c + 8] = static[pi]; c += 8
    u, v = G[si, pi, 2], G[si, pi, 3]
    wd = np.arctan2(u, v)
    out[:, c] = np.hypot(u, v); out[:, c + 1] = np.sin(wd); out[:, c + 2] = np.cos(wd); c += 3
    out[:, c:c + 4] = bias[hall[si], pi]; c += 4
    assert c == len(names)
    return out


def base(si, pi):
    return G[si, pi] + bias[hall[si], pi]


params = dict(objective="regression", learning_rate=a.lr, num_leaves=a.leaves, min_data_in_leaf=a.min_leaf,
              feature_fraction=0.5, bagging_fraction=0.5, bagging_freq=1, lambda_l2=5.0, max_bin=63,
              seed=a.seed, deterministic=True, force_col_wise=True, verbose=-1, num_threads=a.threads)
rng = np.random.default_rng(a.seed)
res = {"ctx": a.ctx, "part": a.part, "hours": a.hours, "vars": a.vars, "args": vars(a), "n_features": len(names),
       "cut": str(cut), "info": {}}
out_t, out_P = [], []
for h in a.hours:
    dh = np.abs(htr[tr_rows] - h)
    win = tr_rows[(dh <= a.half) & (htr[tr_rows] != 0)]
    hw = np.exp(-0.5 * ((htr[win] - h) / a.sigma) ** 2)
    si, pi = np.repeat(win, NP), np.tile(np.arange(NP), len(win))
    wt = np.repeat(hw, NP).astype(np.float32)
    if a.smoke:
        k = np.sort(rng.choice(len(si), 30_000, replace=False))
        si, pi, wt = si[k], pi[k], wt[k]
    fit = before_cut[si]
    es = (~fit) & (hall[si] == h)
    F = feats(si, pi)
    R = Y[si, pi] - base(si, pi)
    log(f"h{h:02d}: window hours {sorted(set(htr[win].tolist()))}, rows {len(si)} (inner fit {fit.sum()}, "
        f"es {es.sum()}), weights {sorted(set(np.round(hw, 3).tolist()))}")
    ds_fit = lgb.Dataset(F[fit], label=np.zeros(fit.sum()), weight=wt[fit], feature_name=names,
                         params={"max_bin": 63}, free_raw_data=False)
    ds_es = lgb.Dataset(F[es], label=np.zeros(es.sum()), reference=ds_fit, free_raw_data=False)
    ds_all = lgb.Dataset(F, label=np.zeros(len(F)), weight=wt, feature_name=names, params={"max_bin": 63},
                         free_raw_data=False)
    nr = 30 if a.smoke else a.rounds
    models = []
    for v, k in zip(a.vars, VI):
        ds_fit.set_label(R[fit, k]); ds_es.set_label(R[es, k])
        ev = {}
        m = lgb.train(params, ds_fit, num_boost_round=nr, valid_sets=[ds_es], valid_names=["es"],
                      callbacks=[lgb.early_stopping(100, verbose=False), lgb.record_evaluation(ev)])
        bi = max(m.best_iteration, 20) if not a.smoke else nr
        es0 = float(np.sqrt((R[es, k] ** 2).mean()))
        es1 = float(ev["es"]["l2"][min(bi, len(ev["es"]["l2"])) - 1] ** 0.5)
        ds_all.set_label(R[:, k])
        mf = lgb.train(params, ds_all, num_boost_round=bi)
        imp = mf.feature_importance("gain")
        top = np.argsort(-imp)[:12]
        res["info"][f"h{h:02d}_{v}"] = {"best_iter": bi, "es_rmse_base": es0, "es_rmse_lgb": es1,
                                       "top_gain": {names[i]: round(float(imp[i] / imp.sum()), 4) for i in top}}
        if a.ctx == "full" and not a.smoke:
            mf.save_model(f"{a.out}/LGBh_full_h{h:02d}_{v}.txt")
        models.append(mf)
        log(f"h{h:02d} {v} best_iter {bi} inner-ES RMSE base {es0:.4f} -> lgb {es1:.4f}")
    del F, ds_fit, ds_es, ds_all
    rows = pred_rows[hall[pred_rows] == h]
    P = np.empty((len(rows), NP, len(VI)), np.float32)
    for s0 in range(0, len(rows), 24):
        rr = rows[s0:s0 + 24]
        sj, pj = np.repeat(rr, NP), np.tile(np.arange(NP), len(rr))
        Fp = feats(sj, pj)
        B = base(sj, pj)[:, VI]
        P[s0:s0 + len(rr)] = (B + np.stack([m_.predict(Fp, num_threads=a.threads) for m_ in models], 1)
                              ).reshape(len(rr), NP, len(VI))
    out_t.append(tall[rows]); out_P.append(P.reshape(len(rows), 70, 35, len(VI)).astype(np.float16))
    log(f"h{h:02d}: predicted {len(rows)} rows")
    res["minutes"] = (time.time() - t0) / 60
    json.dump(res, open(f"{a.out}/LGBh_{TAG}_{a.part}.json", "w"), indent=1, default=float)

tt, PP = np.concatenate(out_t), np.concatenate(out_P)
assert np.isfinite(PP.astype(np.float32)).all()
np.savez(f"{a.out}/LGBh_{TAG}_{a.part}.npz", t=tt, P=PP, vars=np.array(a.vars))
res["minutes"] = (time.time() - t0) / 60
res["n_pred_rows"] = int(len(tt))
json.dump(res, open(f"{a.out}/LGBh_{TAG}_{a.part}.json", "w"), indent=1, default=float)
log("DONE", len(tt), "rows")
