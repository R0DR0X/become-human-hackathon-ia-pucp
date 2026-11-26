"""Tabular residual models (LightGBM from scratch, or TabPFN pretrained) on a long sample x pixel table.

Same outputs as unet.py: {out}/{name}_val.npy, {name}_test.npy (float16, (n,70,35,4)) and {name}.json.
Usage: python train/exp/tabular.py --name lgbm_v1 --model lgbm --split V1
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from scipy.ndimage import gaussian_filter
from common import load, score, splits, hours, gfs_to_wrf, lag_index, VARS

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--split", default="V1", choices=["V1", "V2", "full"])
p.add_argument("--model", default="lgbm", choices=["lgbm", "tabpfn"])
p.add_argument("--max-rows", type=int, default=None)
p.add_argument("--rounds", type=int, default=2000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--bias-days", type=int, default=0, help="estimate the hour/cell bias from the last N days of the training split (0 = all)")
p.add_argument("--recent-days", type=int, default=0, help="upweight the last N days of the training split")
p.add_argument("--recent-weight", type=float, default=1.0)
p.add_argument("--refit", action="store_true", help="after early stopping, retrain on ALL training days with best_iter rounds")
p.add_argument("--extra", action="store_true", help="add large-scale GFS state and +-3 h wind lags")
p.add_argument("--out", default="out")
a = p.parse_args()
max_rows = a.max_rows or (3_000_000 if a.model == "lgbm" else 10_000)
rng = np.random.default_rng(a.seed)
os.makedirs(a.out, exist_ok=True)
t0 = time.time()

d = load()
ntr = len(d["ttr"])
tall = np.concatenate([d["ttr"], d["tte"]])
hall = hours(tall)
G = gfs_to_wrf(np.concatenate([d["Xtr"], d["Xte"]]), d)          # (N,70,35,4)
N, H, W, _ = G.shape
P = H * W
Gf = G.reshape(N, P, 4)
Ytr = d["Ytr"]; Yf = Ytr.reshape(ntr, P, 4)
idx = np.concatenate([lag_index(d["ttr"], [-1, 0, 1]), lag_index(d["tte"], [-1, 0, 1]) + ntr])
idx3 = np.concatenate([lag_index(d["ttr"], [-3, 3]), lag_index(d["tte"], [-3, 3]) + ntr])
Xc = np.concatenate([d["Xtr"], d["Xte"]])
glob_state = np.concatenate([Xc.mean((1, 2)), Xc.std((1, 2)),
                             Xc[:, :8].mean((1, 2)) - Xc[:, 9:].mean((1, 2)),      # north-south gradient
                             Xc[:, :, :6].mean((1, 2)) - Xc[:, :, 7:].mean((1, 2))], 1).astype(np.float32)  # west-east

if a.split == "full":
    tr = np.ones(ntr, bool); va = np.zeros(ntr, bool)
else:
    tr, va = splits(d["ttr"])[a.split]
htr = hours(d["ttr"])
import pandas as pd
ts_tr = pd.to_datetime(d["ttr"], format="%Y%m%d%H")
last = ts_tr[tr].max()
recent_of = lambda days: tr & (ts_tr >= last - pd.Timedelta(days=days)) if days > 0 else tr
bm = recent_of(a.bias_days)
corr = np.stack([(Yf[bm] - Gf[:ntr][bm])[htr[bm] == k].mean(0) for k in range(24)]).astype(np.float32)  # (24,P,4)
wsample = np.where(recent_of(a.recent_days) & (a.recent_days > 0), a.recent_weight, 1.0)

# static per-pixel features
dem = d["dem"].astype(np.float64)
gy, gx = np.gradient(dem, 3000.0)
slope = np.arctan(np.hypot(gx, gy))
aspect = np.arctan2(-gx, -gy)                                      # downslope direction, radians
LAT, LON = np.meshgrid(d["wlat"], d["wlon"], indexing="ij")
static = np.stack([dem, slope, np.sin(aspect), np.cos(aspect),
                   dem - gaussian_filter(dem, 1.7), dem - gaussian_filter(dem, 4.5),
                   gaussian_filter(dem, 1) - gaussian_filter(dem, 4), LAT, LON], -1).reshape(P, -1).astype(np.float32)
slope_f, aspect_f = slope.ravel(), aspect.ravel()
static_names = ["dem", "slope", "asp_sin", "asp_cos", "tpi500", "tpi_gfs", "lap", "lat", "lon"]
names = [f"g{l}_{v}" for l in ("m1", "0", "p1") for v in VARS] + [f"bias_{v}" for v in VARS] + \
        ["spd", "dir_sin", "dir_cos", "alpha", "h_sin", "h_cos"] + static_names
if a.extra:
    names += ["u_m3", "v_m3", "u_p3", "v_p3"] + [f"glob_{k}_{v}" for k in ("mean", "std", "dns", "dwe") for v in VARS]


def feats(si, pi):
    """Feature matrix for (sample, pixel) pairs; si are global sample indices."""
    lag = idx[si]
    cols = [Gf[lag[:, j], pi] for j in range(3)]
    cols.append(corr[hall[si], pi])
    u, v = Gf[si, pi, 2], Gf[si, pi, 3]
    wdir = np.arctan2(u, v)                                         # direction the wind blows towards
    alpha = np.arctan(np.tan(slope_f[pi]) * np.cos(wdir - aspect_f[pi]))
    ang = 2 * np.pi * hall[si] / 24
    cols.append(np.stack([np.hypot(u, v), np.sin(wdir), np.cos(wdir), alpha, np.sin(ang), np.cos(ang)], 1))
    cols.append(static[pi])
    if a.extra:
        cols += [Gf[idx3[si, 0], pi][:, 2:], Gf[idx3[si, 1], pi][:, 2:], glob_state[si]]
    return np.concatenate(cols, 1).astype(np.float32)


def base(si, pi):
    return Gf[si, pi] + corr[hall[si], pi]


def sample_rows(samples, n):
    si = rng.choice(samples, n); pi = rng.integers(0, P, n)
    return si, pi


tr_s = np.where(tr)[0]
cut = tr_s[int(len(tr_s) * 0.9)]                                    # last 10% (in time) for early stopping
fit_s, es_s = tr_s[tr_s < cut], tr_s[tr_s >= cut]
si, pi = sample_rows(fit_s, max_rows)
Xfit, Rfit = feats(si, pi), Yf[si, pi] - base(si, pi)
info = {}

if a.model == "lgbm":
    import lightgbm as lgb
    si2, pi2 = sample_rows(es_s, min(300_000, max_rows // 5))
    Xes, Res = feats(si2, pi2), Yf[si2, pi2] - base(si2, pi2)
    if a.refit:
        si_all, pi_all = sample_rows(tr_s, max_rows)
        Xall_, Rall_ = feats(si_all, pi_all), Yf[si_all, pi_all] - base(si_all, pi_all)
    models = []
    for k, v in enumerate(VARS):
        params = dict(objective="regression", learning_rate=0.05, num_leaves=127, min_data_in_leaf=200,
                      feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                      seed=a.seed, verbose=-1, num_threads=os.cpu_count())
        m = lgb.train(params, lgb.Dataset(Xfit, Rfit[:, k], weight=wsample[si], feature_name=names),
                      num_boost_round=a.rounds, valid_sets=[lgb.Dataset(Xes, Res[:, k])],
                      callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(200)])
        info[v] = {"best_iter": m.best_iteration}
        if a.refit:
            m = lgb.train(params, lgb.Dataset(Xall_, Rall_[:, k], weight=wsample[si_all], feature_name=names),
                          num_boost_round=max(m.best_iteration, 50))
            m.best_iteration = 0  # use all trees
        models.append(m)
        m.save_model(f"{a.out}/{a.name}_{v}.txt")
        print(v, "best_iter", m.best_iteration, flush=True)
    predict_res = lambda X: np.stack([m.predict(X, num_iteration=m.best_iteration or None) for m in models], 1)
    scored_only = False
else:
    try:
        import torch
        from tabpfn import TabPFNRegressor
        models = []
        for k, v in enumerate(VARS):
            m = TabPFNRegressor(device="cuda" if torch.cuda.is_available() else "cpu", random_state=a.seed)
            m.fit(Xfit, Rfit[:, k])
            models.append(m)
            print(v, "fitted", flush=True)
    except Exception as e:  # gated weights, missing package, OOM...
        msg = f"{type(e).__name__}: {e}"
        print("TABPFN_ERROR", msg, flush=True)
        json.dump({"name": a.name, "args": vars(a), "error": msg}, open(f"{a.out}/{a.name}.json", "w"), indent=1)
        sys.exit(2)

    def predict_res(X):
        return np.stack([np.concatenate([m.predict(X[i:i + 20000]) for i in range(0, len(X), 20000)])
                         for m in models], 1)
    scored_only = True
del Xfit, Rfit


def predict_samples(samples, t):
    """Full (n,70,35,4) prediction; tabpfn only predicts scored hours and copies the base elsewhere."""
    out = np.empty((len(samples), P, 4), np.float32)
    allp = np.arange(P)
    for j, s in enumerate(samples):
        sv = np.full(P, s)
        b = base(sv, allp)
        if scored_only and hall[s] % 3 != 0:
            out[j] = b
        else:
            out[j] = b + predict_res(feats(sv, allp))
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    return out.reshape(len(samples), H, W, 4)


res = {"name": a.name, "args": vars(a), "model": a.model, "rows": max_rows, "scored_only": scored_only, "info": info}
va_s = np.where(va)[0]
if len(va_s):
    Pva = predict_samples(va_s, d["ttr"][va_s])
    s, r = score(Pva, Ytr[va_s], d["ttr"][va_s])
    res.update(val_score=s, val_rmse={k: float(x) for k, x in r.items()})
    np.save(f"{a.out}/{a.name}_val.npy", Pva.astype(np.float16))
    print("VAL", s, r, flush=True)
Pte = predict_samples(np.arange(ntr, N), d["tte"])
np.save(f"{a.out}/{a.name}_test.npy", Pte.astype(np.float16))
res["minutes"] = (time.time() - t0) / 60
json.dump(res, open(f"{a.out}/{a.name}.json", "w"), indent=1)
print("RESULT", json.dumps({k: res.get(k) for k in ("name", "val_score", "val_rmse", "minutes")}), flush=True)
