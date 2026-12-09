"""T9 H1 step A (CPU): does the slow GFS state (causal k-day running means) predict the day-to-day / month-to-month
shift of the raw residual R = WRF - interpolated GFS?  Target: daily mean of R minus its per-hour training mean
(hour-composition safe), per pixel and variable.  Ridge per pixel and variable, fitted on days before the fold.

  .venv/bin/python train/exp/t9_slow_a.py      # writes out/t9/t9_slow_a.json
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from common import load, hours, gfs_to_wrf, VARS

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "t9")
d = load()
t, Y = d["ttr"], d["Ytr"]
G = gfs_to_wrf(d["Xtr"], d)
R = Y - G
h = hours(t)
day = np.array([k[:8] for k in t])
ud = np.unique(day)
dnum = np.array([(np.datetime64(f"{u[:4]}-{u[4:6]}-{u[6:8]}") - np.datetime64("2024-01-01")).astype(int) for u in ud])
Gd = np.stack([G[day == u].mean(0) for u in ud]).astype(np.float64)            # (nd,70,35,4) daily mean GFS
Gdom = Gd.mean((1, 2))                                                          # (nd,4)


def runmean(X, k):
    """Causal k-calendar-day running mean over the available days (window [D-k+1, D])."""
    out = np.empty_like(X)
    for i, x in enumerate(dnum):
        m = (dnum > x - k) & (dnum <= x)
        out[i] = X[m].mean(0)
    return out


FEAT = {k: (runmean(Gdom, k), runmean(Gd, k)) for k in (1, 3, 7, 15)}
FOLDS = {"VM": ("20240501", "20240601"), "V1": ("20240601", "20240701")}
VARIANTS = {"dom_k1": ([1], "dom"), "dom_k3_7_15": ([3, 7, 15], "dom"), "pix_k3_7_15": ([3, 7, 15], "pix"),
            "dompix_k3_7_15": ([3, 7, 15], "both"), "dompix_k1": ([1], "both"), "dompix_k1_3_7_15": ([1, 3, 7, 15], "both")}
LAMS = (0.01, 0.1, 1.0)
out = {}
for fold, (a, b) in FOLDS.items():
    fit_d = ud < a; prd_d = (ud >= a) & (ud < b)
    fit_h = day < a
    corr = np.stack([R[fit_h & (h == q)].mean(0) for q in range(24)])
    Ad = np.stack([(R[day == u] - corr[h[day == u]]).mean(0) for u in ud]).astype(np.float64)   # (nd,70,35,4)
    Atr, Ava = Ad[fit_d], Ad[prd_d]
    ref_i = Atr.mean(0)                                                    # training-period mean (~0)
    last = fit_d & (dnum > dnum[fit_d].max() - 30)
    ref_ii = Ad[last].mean(0)
    mse = lambda P: ((Ava - P) ** 2).mean((0, 1, 2))                       # per var, daily
    shift = lambda P: ((Ava.mean(0) - P.mean(0) if P.ndim == 4 else Ava.mean(0) - P) ** 2).mean((0, 1))   # fold-mean
    res = out[fold] = {"days_fit": int(fit_d.sum()), "days_pred": int(prd_d.sum()),
                       "fold_shift_rms": dict(zip(VARS, np.round(np.sqrt((Ava.mean(0) ** 2).mean((0, 1))), 3).tolist())),
                       "ref_i_mse": dict(zip(VARS, np.round(mse(ref_i), 4).tolist())),
                       "ref_ii_mse": dict(zip(VARS, np.round(mse(ref_ii), 4).tolist()))}
    si, sii = shift(ref_i), shift(ref_ii)
    for name, (ks, kind) in VARIANTS.items():
        for lam in LAMS:
            P = np.empty_like(Ava)
            for v in range(4):
                cols = []
                for k in ks:
                    dm, pm = FEAT[k]
                    if kind in ("dom", "both"):
                        cols += [np.broadcast_to(dm[:, j][:, None, None], Gd.shape[:3]) for j in range(4)]
                    if kind in ("pix", "both"):
                        cols += [pm[..., j] for j in range(4)]
                X = np.stack(cols, -1).reshape(len(ud), -1, len(cols))             # (nd,P,F)
                mu, sd = X[fit_d].mean(0), X[fit_d].std(0) + 1e-9
                X = (X - mu) / sd
                Xt, Xv = X[fit_d], X[prd_d]
                y = Atr[..., v].reshape(fit_d.sum(), -1)
                ym = y.mean(0)
                n = fit_d.sum()
                Am = np.einsum("npi,npj->pij", Xt, Xt) + lam * n * np.eye(len(cols))[None]
                w = np.linalg.solve(Am, np.einsum("npi,np->pi", Xt, y - ym)[..., None])[..., 0]
                P[..., v] = (ym + np.einsum("npi,pi->np", Xv, w)).reshape(Ava.shape[:3])
            m = mse(P); s = shift(P)
            res[f"{name}|lam{lam}"] = {
                "skill_vs_trainmean": dict(zip(VARS, np.round(1 - m / mse(ref_i), 3).tolist())),
                "skill_vs_last30": dict(zip(VARS, np.round(1 - m / mse(ref_ii), 3).tolist())),
                "foldshift_explained_vs_trainmean": dict(zip(VARS, np.round(1 - s / si, 3).tolist())),
                "foldshift_explained_vs_last30": dict(zip(VARS, np.round(1 - s / sii, 3).tolist()))}
    res["last30_skill_vs_trainmean"] = dict(zip(VARS, np.round(1 - mse(ref_ii) / mse(ref_i), 3).tolist()))
    res["last30_foldshift_explained"] = dict(zip(VARS, np.round(1 - sii / si, 3).tolist()))

json.dump(out, open(f"{D}/t9_slow_a.json", "w"), indent=1)
for fold, res in out.items():
    print(f"\n== {fold} fit {res['days_fit']} d, predict {res['days_pred']} d; fold-mean shift rms {res['fold_shift_rms']}")
    print("last30 vs trainmean: daily skill", res["last30_skill_vs_trainmean"], "foldshift", res["last30_foldshift_explained"])
    print(f"{'variant':26s} {'daily skill vs train-mean':32s} {'vs last30':32s} {'fold shift expl. vs train-mean':32s} vs last30")
    f = lambda x: " ".join(f"{x[v]:+.2f}" for v in VARS)
    for k, x in res.items():
        if "|" in k:
            print(f"{k:26s} {f(x['skill_vs_trainmean']):32s} {f(x['skill_vs_last30']):32s} "
                  f"{f(x['foldshift_explained_vs_trainmean']):32s} {f(x['foldshift_explained_vs_last30'])}")
