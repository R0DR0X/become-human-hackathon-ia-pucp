"""T13 family B: joint multivariate per-pixel ridge (CPU).

Idea: Knyazhitskiy 2026 (odd/tasks/model-iteration.md L35, R3): one linear model per WRF pixel whose features are
ALL input variables jointly (not each variable from its own predictor, as the classical MOS B2 / unet.py --target mos).
Per WRF pixel p:
  features = bilinearly interpolated GFS (common.gfs_to_wrf) of RH, T, U, V at lags -2..+2 (common.lag_index, per
             period), hour-of-day harmonics k = 1..H, optionally the raw GFS neighbourhood around the nearest
             GFS cell (3x3 or 5x5 via --nsize; all 4 variables, at the --nbr lags), optionally GFS(lag 0) x the first
             hour harmonic (--inter); standardized with the fit rows' per-pixel mean/std
  targets  = all 4 variables, as residuals Y - GFS_interp(lag 0) (so the ridge shrinks towards GFS + mean offset)
  ridge    = intercept unpenalized; lambda = factor x n_fit, the factor chosen per variable on an inner time split
             INSIDE the fold's training hours (last --inner-days days held out; scored hours, official RMSE), then
             the model is refit on all the fold's training hours.
Validation never touches the fold's labels for fitting or selection; split=full fits on every training hour.

  python train/exp/fam2/fam_b.py --name FB_v1 --split V1 --out train/exp/out/fam2
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np
import pandas as pd
from common import load, score, splits, hours, scored, gfs_to_wrf, lag_index, C, VARS

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--split", default="V1", choices=["VM", "V1", "full"])
p.add_argument("--lags", default="-2,-1,0,1,2")
p.add_argument("--nbr", default="", help="lags of the raw 3x3 GFS neighbourhood features, e.g. '0' (empty = off)")
p.add_argument("--harm", type=int, default=3, help="number of hour-of-day harmonics")
p.add_argument("--nsize", type=int, default=3, choices=[3, 5], help="neighbourhood size (3x3 or 5x5 GFS cells)")
p.add_argument("--inter", action="store_true", help="add interpolated GFS (lag 0) x first hour harmonic (sin, cos)")
p.add_argument("--inner-days", type=int, default=30)
p.add_argument("--lams", default="1e-4,1e-3,3e-3,1e-2,3e-2,0.1,0.3,1,3", help="lambda / n_fit grid")
p.add_argument("--mem-mb", type=float, default=200, help="target size of one float64 feature chunk")
p.add_argument("--out", default="out")
a = p.parse_args()
t0 = time.time()
os.makedirs(a.out, exist_ok=True)
lags = [int(x) for x in a.lags.split(",")]
nbr = [int(x) for x in a.nbr.split(",")] if a.nbr else []
lams = [float(x) for x in a.lams.split(",")]

d = load()
Xall = np.concatenate([d["Xtr"], d["Xte"]])
tall = np.concatenate([d["ttr"], d["tte"]])
ntr, N = len(d["ttr"]), len(tall)
NP = 70 * 35
G = gfs_to_wrf(Xall, d).reshape(N, NP, 4)
Y = d["Ytr"].reshape(ntr, NP, 4)
idx = np.concatenate([lag_index(d["ttr"], lags), lag_index(d["tte"], lags) + ntr])
idxn = np.concatenate([lag_index(d["ttr"], nbr), lag_index(d["tte"], nbr) + ntr]) if nbr else None
ang = 2 * np.pi * hours(tall) / 24
harm = np.stack([f(k * ang) for k in range(1, a.harm + 1) for f in (np.sin, np.cos)], 1).astype(np.float32)
gi = np.abs(d["wlat"][:, None] - d["glat"][None]).argmin(1)            # nearest GFS row per WRF row
gj = np.abs(d["wlon"][:, None] - d["glon"][None]).argmin(1)
PI, PJ = np.meshgrid(gi, gj, indexing="ij")
PI, PJ = PI.ravel(), PJ.ravel()                                       # per WRF pixel (flattened)
OFF = range(-(a.nsize // 2), a.nsize // 2 + 1)
NF = 4 * len(lags) + 2 * a.harm + 4 * a.nsize ** 2 * len(nbr) + (8 if a.inter else 0)
j0 = lags.index(0)

if a.split == "full":
    tr, va = np.ones(ntr, bool), np.zeros(ntr, bool)
    pred_rows = np.arange(ntr, N)
else:
    tr, va = splits(d["ttr"])[a.split]
    pred_rows = np.where(va)[0]
tr_rows = np.where(tr)[0]
ts = pd.to_datetime(d["ttr"], format="%Y%m%d%H")
cut = ts[tr_rows].max() - pd.Timedelta(days=a.inner_days)
in_fit = tr_rows[ts[tr_rows] <= cut]
in_val = tr_rows[ts[tr_rows] > cut]
in_val_s = in_val[scored(d["ttr"][in_val])]
print(f"{a.name}: F={NF} fit {len(tr_rows)} (inner {len(in_fit)} / {len(in_val)}) pred {len(pred_rows)}", flush=True)


def features(pix, rows):
    """(len(rows), len(pix), NF) float64."""
    parts = [G[np.ix_(idx[rows, j], pix)] for j in range(len(lags))]
    for j in range(len(nbr)):
        Xl = Xall[idxn[rows, j]]
        for di in OFF:
            for dj in OFF:
                parts.append(Xl[:, np.clip(PI[pix] + di, 0, 16), np.clip(PJ[pix] + dj, 0, 12)])
    parts.append(np.broadcast_to(harm[rows][:, None], (len(rows), len(pix), harm.shape[1])))
    if a.inter:
        parts += [parts[j0] * harm[rows][:, None, k:k + 1] for k in (0, 1)]
    return np.concatenate(parts, -1).astype(np.float64)


def ridge(pix, fit, pred, lam_list):
    """Fit on rows `fit`, predict rows `pred` for every lambda: returns list of (len(pred), len(pix), 4) residuals."""
    A = features(pix, fit)
    mu, sd = A.mean(0), A.std(0) + 1e-6
    A = ((A - mu) / sd).transpose(1, 0, 2)                              # (c,n,F)
    R = (Y[np.ix_(fit, pix)] - G[np.ix_(fit, pix)]).astype(np.float64)
    rm = R.mean(0)                                                      # (c,4)  unpenalized intercept
    R = (R - rm).transpose(1, 0, 2)                                     # (c,n,4)
    Gm = A.transpose(0, 2, 1) @ A                                       # (c,F,F)
    QB = A.transpose(0, 2, 1) @ R                                       # (c,F,4)
    e, Q = np.linalg.eigh(Gm)
    QB = Q.transpose(0, 2, 1) @ QB
    del A, R, Gm
    Z = ((features(pix, pred) - mu) / sd).transpose(1, 0, 2) @ Q        # (c,m,F)
    n = len(fit)
    out = []
    for lam in lam_list:
        coef = QB / (np.maximum(e, 0) + lam * n)[..., None]
        out.append((Z @ coef).transpose(1, 0, 2) + rm[None])            # (m,c,4)
    return out


chunk = max(35, int(a.mem_mb * 1e6 / (8 * ntr * NF)))
blocks = [np.arange(s, min(s + chunk, NP)) for s in range(0, NP, chunk)]

# 1) inner time split: SSE per lambda and variable on the scored inner-validation hours
sse = np.zeros((len(lams), 4))
for pix in blocks:
    outs = ridge(pix, in_fit, in_val_s, lams)
    truth = Y[np.ix_(in_val_s, pix)] - G[np.ix_(in_val_s, pix)]
    for k, o in enumerate(outs):
        sse[k] += ((o - truth) ** 2).sum((0, 1))
inner_rmse = np.sqrt(sse / (len(in_val_s) * NP))
best = inner_rmse.argmin(0)
lam_v = [lams[b] for b in best]
inner_score = 1 - (inner_rmse[best, range(4)] / C).mean()
print("inner r=RMSE/C per lambda:\n", np.round(inner_rmse / C, 4), "\nchosen", dict(zip(VARS, lam_v)),
      f"inner score {inner_score:.4f}", flush=True)

# 2) refit on all fold training hours with the chosen lambda per variable
uniq = sorted(set(lam_v))
P = np.empty((len(pred_rows), NP, 4), np.float32)
for pix in blocks:
    outs = dict(zip(uniq, ridge(pix, tr_rows, pred_rows, uniq)))
    for v in range(4):
        P[:, pix, v] = outs[lam_v[v]][..., v] + G[np.ix_(pred_rows, pix)][..., v]
P = P.reshape(len(pred_rows), 70, 35, 4)
P[..., 0] = np.clip(P[..., 0], 0, 100)
res = {"name": a.name, "family": "B (joint multivariate per-pixel ridge)", "args": vars(a), "n_features": NF,
       "lambda_over_n": dict(zip(VARS, lam_v)), "inner_rmse_over_C": (inner_rmse / C).round(5).tolist(),
       "inner_score": inner_score}
if a.split == "full":
    np.save(f"{a.out}/{a.name}_test.npy", P.astype(np.float16))
else:
    s, r = score(P, d["Ytr"][pred_rows], d["ttr"][pred_rows])
    res.update(val_score=s, val_rmse={k: float(v) for k, v in r.items()})
    np.save(f"{a.out}/{a.name}_val.npy", P.astype(np.float16))
res["minutes"] = (time.time() - t0) / 60
json.dump(res, open(f"{a.out}/{a.name}.json", "w"), indent=1)
print("RESULT", json.dumps({k: res.get(k) for k in ("name", "val_score", "val_rmse", "lambda_over_n", "minutes")}),
      flush=True)
