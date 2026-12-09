"""T22b: LightGBM blend member with the 3x3 GFS neighbourhood (path 2 of L50; R3 FMI XGBoost, Schulz & Lerch 2021).

One global model per variable over the long (hour x WRF pixel) table of one context:
  features  bilinear GFS (common.gfs_to_wrf) of RH, T, U, V at lags -1, 0, +1 (12); the raw 3x3 GFS cells around the
            nearest GFS cell of the pixel, 4 variables, lags -1, 0, +1 (108; same cells as fam_b.py FBn3); hour of day as
            an integer (1); static terrain: dem, HDIFF = dem - GFS-box-mean dem (unet.py --hdiff), lat, lon, slope,
            sin/cos aspect, TPI (dem - gaussian(dem, 1.7)) (8); GFS wind speed and sin/cos direction at lag 0 (3);
            the out-of-fold FBn3 ridge correction R - G (4) and the hour x pixel mean bias of the context's training
            hours (4).  140 features, float32.
  target    Y - base, base = FBn3 out-of-fold ridge prediction R (--target ridge; T23 ridge_oof.py, 5 date blocks)
            or GFS + hour x pixel bias (--target bias).  The member = base + LightGBM residual (RH clipped 0..100).
  fitting   inner early stopping on the last --es-days days of the context's training hours (scored hours only,
            rows the inner fit never sees), then a refit on ALL the context's training hours with best_iter rounds.
            Uniform random (hour, pixel) row subsample of --rows; fixed seed.
Contexts: V1 (train < June, predict June + test), VM (train < May, predict May + test), full (all training -> test).
The ridge file of a context is the T23 output FBn3oof_{v1,vm,full}.npz: training rows predicted out-of-fold by the
other date blocks of that context's training rows, held-out/test rows by the ridge fitted on all of them, so nothing
fitted for a fold sees that fold's WRF.

  python train/exp/t22b/t22b_lgb.py --ctx V1 --targets ridge bias --oof train/exp/out/t23/FBn3oof_v1.npz --out OUT
Writes OUT/LGB{r,b}_{v1,vm,full}{_val,_test}.npy (float16, (n,70,35,4)) and .json (scores, best_iter, importances).
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from common import load, score, splits, hours, scored, gfs_to_wrf, lag_index, interp_matrix, VARS
import lightgbm as lgb

p = argparse.ArgumentParser()
p.add_argument("--ctx", required=True, choices=["V1", "VM", "full"])
p.add_argument("--targets", nargs="+", default=["ridge", "bias"], choices=["ridge", "bias"])
p.add_argument("--oof", required=True, help="T23 FBn3oof_<ctx>.npz")
p.add_argument("--rows", type=int, default=2_500_000)
p.add_argument("--es-rows", type=int, default=400_000)
p.add_argument("--es-days", type=int, default=12)
p.add_argument("--rounds", type=int, default=2000)
p.add_argument("--lr", type=float, default=0.06)
p.add_argument("--leaves", type=int, default=127)
p.add_argument("--min-leaf", type=int, default=400)
p.add_argument("--threads", type=int, default=os.cpu_count())
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="out")
a = p.parse_args()
t0 = time.time()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(a.seed)
TAG = {"V1": "v1", "VM": "vm", "full": "full"}[a.ctx]
log = lambda *s: print(f"[{(time.time() - t0) / 60:6.1f} min]", *s, flush=True)

d = load()
Xall = np.concatenate([d["Xtr"], d["Xte"]])
tall = np.concatenate([d["ttr"], d["tte"]])
ntr, N = len(d["ttr"]), len(tall)
NP = 70 * 35
G = gfs_to_wrf(Xall, d).reshape(N, NP, 4)
Y = d["Ytr"].reshape(ntr, NP, 4)
z = np.load(a.oof)
assert str(z["split"]) == a.ctx and (z["t"].astype(str) == tall).all(), "ridge file does not match the context"
R = z["P"].astype(np.float32).reshape(N, NP, 4)
del z
LAGS = [-1, 0, 1]
idx = np.concatenate([lag_index(d["ttr"], LAGS), lag_index(d["tte"], LAGS) + ntr])
hall = hours(tall)

# static terrain (pixel order = WRF row-major, row 0 = south, as gfs_to_wrf)
dem = d["dem"].astype(np.float64)
gi = np.abs(d["wlat"][:, None] - d["glat"][None]).argmin(1)
gj = np.abs(d["wlon"][:, None] - d["glon"][None]).argmin(1)
box = np.full((len(d["glat"]), len(d["glon"])), np.nan)                # unet.py --hdiff, same construction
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

# context rows
if a.ctx == "full":
    tr = np.ones(ntr, bool)
    pred_sets = {"test": np.arange(ntr, N)}
else:
    tr, va = splits(d["ttr"])[a.ctx]
    pred_sets = {"val": np.where(va)[0], "test": np.arange(ntr, N)}
tr_rows = np.where(tr)[0]
htr = hall[:ntr]
bias = np.zeros((24, NP, 4), np.float32)                                 # hour x pixel mean of Y - G, context rows
for h in range(24):
    r = tr_rows[htr[tr_rows] == h]
    bias[h] = (Y[r] - G[r]).mean(0)
ts = pd.to_datetime(d["ttr"], format="%Y%m%d%H")
cut = ts[tr_rows].max() - pd.Timedelta(days=a.es_days)
in_fit = tr_rows[ts[tr_rows] <= cut]
in_es = tr_rows[(ts[tr_rows] > cut) & scored(d["ttr"][tr_rows])]

names = [f"g{l}_{v}" for l in ("m1", "0", "p1") for v in VARS]
names += [f"n{l}_{di + 1}{dj + 1}_{v}" for l in ("m1", "0", "p1") for di in OFF for dj in OFF for v in VARS]
names += ["hour", "dem", "hdiff", "lat", "lon", "slope", "asp_sin", "asp_cos", "tpi", "spd", "dir_sin", "dir_cos"]
names += [f"ridge_{v}" for v in VARS] + [f"bias_{v}" for v in VARS]


def feats(si, pi):
    """(n, 140) float32 for (row, pixel) pairs; si index the concatenated train+test rows."""
    out = np.empty((len(si), len(names)), np.float32)
    c = 0
    for j in range(3):
        out[:, c:c + 4] = G[idx[si, j], pi]; c += 4
    for j in range(3):
        Xl = idx[si, j]
        for di in OFF:
            for dj in OFF:
                out[:, c:c + 4] = Xall[Xl, np.clip(PI[pi] + di, 0, 16), np.clip(PJ[pi] + dj, 0, 12)]; c += 4
    out[:, c] = hall[si]; c += 1
    out[:, c:c + 8] = static[pi]; c += 8
    u, v = G[si, pi, 2], G[si, pi, 3]
    wd = np.arctan2(u, v)
    out[:, c] = np.hypot(u, v); out[:, c + 1] = np.sin(wd); out[:, c + 2] = np.cos(wd); c += 3
    out[:, c:c + 4] = R[si, pi] - G[si, pi]; c += 4
    out[:, c:c + 4] = bias[hall[si], pi]; c += 4
    assert c == len(names)
    return out


def base(target, si, pi):
    return R[si, pi] if target == "ridge" else G[si, pi] + bias[hall[si], pi]


def sample(rows, n):
    return rng.choice(rows, n), rng.integers(0, NP, n)


s_fit, s_es, s_all = sample(in_fit, a.rows), sample(in_es, a.es_rows), sample(tr_rows, a.rows)
F_fit, F_es, F_all = feats(*s_fit), feats(*s_es), feats(*s_all)
yt = {k: Y[s[0], s[1]] for k, s in (("fit", s_fit), ("es", s_es), ("all", s_all))}
log(f"{a.ctx}: features {len(names)}, train rows {len(tr_rows)} (inner fit {len(in_fit)}, es {len(in_es)} scored)")
params = dict(objective="regression", learning_rate=a.lr, num_leaves=a.leaves, min_data_in_leaf=a.min_leaf,
              feature_fraction=0.5, bagging_fraction=0.5, bagging_freq=1, lambda_l2=5.0, max_bin=63,
              seed=a.seed, deterministic=True, force_col_wise=True, verbose=-1, num_threads=a.threads)
ds_fit = lgb.Dataset(F_fit, label=np.zeros(len(F_fit)), feature_name=names, params={"max_bin": 63}, free_raw_data=False)
ds_es = lgb.Dataset(F_es, label=np.zeros(len(F_es)), reference=ds_fit, free_raw_data=False)
ds_all = lgb.Dataset(F_all, label=np.zeros(len(F_all)), feature_name=names, params={"max_bin": 63}, free_raw_data=False)

for target in a.targets:
    name = f"LGB{target[0]}_{TAG}"
    models, info = [], {}
    rt = {k: (yt[k] - base(target, *s)) for k, s in (("fit", s_fit), ("es", s_es), ("all", s_all))}
    for k, v in enumerate(VARS):
        ds_fit.set_label(rt["fit"][:, k]); ds_es.set_label(rt["es"][:, k])
        ev = {}
        m = lgb.train(params, ds_fit, num_boost_round=a.rounds, valid_sets=[ds_es], valid_names=["es"],
                      callbacks=[lgb.early_stopping(100, verbose=False), lgb.record_evaluation(ev)])
        bi = max(m.best_iteration, 20)
        es_rmse0 = float(np.sqrt((rt["es"][:, k] ** 2).mean()))
        es_rmse = float(ev["es"]["l2"][bi - 1] ** 0.5)
        ds_all.set_label(rt["all"][:, k])
        mf = lgb.train(params, ds_all, num_boost_round=bi)
        imp = mf.feature_importance("gain")
        top = np.argsort(-imp)[:15]
        info[v] = {"best_iter": bi, "es_rmse_base": es_rmse0, "es_rmse_lgb": es_rmse,
                   "top_gain": {names[i]: round(float(imp[i] / imp.sum()), 4) for i in top}}
        models.append(mf)
        mf.save_model(f"{a.out}/{name}_{v}.txt")
        log(name, v, "best_iter", bi, f"inner-ES RMSE base {es_rmse0:.4f} -> lgb {es_rmse:.4f}")
    res = {"name": name, "ctx": a.ctx, "target": target, "args": vars(a), "features": names, "info": info}
    for key, rows in pred_sets.items():
        P = np.empty((len(rows), NP, 4), np.float32)
        allp = np.arange(NP)
        for s0 in range(0, len(rows), 24):
            rr = rows[s0:s0 + 24]
            si, pi = np.repeat(rr, NP), np.tile(allp, len(rr))
            F = feats(si, pi)
            res_ = np.stack([m.predict(F, num_threads=a.threads) for m in models], 1)
            P[s0:s0 + len(rr)] = (base(target, si, pi) + res_).reshape(len(rr), NP, 4)
        P = P.reshape(len(rows), 70, 35, 4)
        P[..., 0] = np.clip(P[..., 0], 0, 100)
        np.save(f"{a.out}/{name}_{key}.npy", P.astype(np.float16))
        if key == "val":
            s, r = score(P, d["Ytr"][rows], d["ttr"][rows])
            Bv = base(target, np.repeat(rows, NP), np.tile(np.arange(NP), len(rows))).reshape(P.shape)
            Bv[..., 0] = np.clip(Bv[..., 0], 0, 100)
            sb, rb = score(Bv, d["Ytr"][rows], d["ttr"][rows])
            res.update(val_score=s, val_rmse={k_: float(x) for k_, x in r.items()},
                       base_val_score=sb, base_val_rmse={k_: float(x) for k_, x in rb.items()})
            log(name, "VAL", round(s, 5), r, "base", round(sb, 5), rb)
    res["minutes"] = (time.time() - t0) / 60
    json.dump(res, open(f"{a.out}/{name}.json", "w"), indent=1, default=float)
    print("RESULT", json.dumps({k: res.get(k) for k in ("name", "val_score", "val_rmse", "base_val_score", "minutes")}),
          flush=True)
log("DONE")
