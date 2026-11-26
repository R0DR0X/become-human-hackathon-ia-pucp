"""T2: classical baselines scored with the official metric on temporal splits."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from common import load, score, splits, hours, gfs_to_wrf, lag_index

d = load()
Xtr, Ytr, t = d["Xtr"], d["Ytr"], d["ttr"]
G = gfs_to_wrf(Xtr, d)  # (n,70,35,4)
h = hours(t)


def features(G, t, lags=(-1, 0, 1)):
    idx = lag_index(t, lags)
    hh = hours(t)
    parts = [G[idx[:, j]] for j in range(len(lags))]  # each (n,70,35,4)
    n, H, W, _ = G.shape
    ang = 2 * np.pi * hh / 24
    harm = np.stack([np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang), np.ones_like(ang)], 1)
    harm = np.broadcast_to(harm[:, None, None, :], (n, H, W, 5))
    return np.concatenate(parts + [harm], -1).astype(np.float32)  # (n,70,35,F)


def ridge_fit_predict(Ftr, Ytr, Fva, lam=1.0):
    n, H, W, Fd = Ftr.shape
    A = Ftr.reshape(n, H * W, Fd)
    mu = A.mean(0, keepdims=True); sd = A.std(0, keepdims=True) + 1e-6
    sd[..., -1] = 1; mu[..., -1] = 0
    A = (A - mu) / sd
    B = (Fva.reshape(len(Fva), H * W, Fd) - mu) / sd
    R = lam * np.eye(Fd); R[-1, -1] = 0  # never shrink the intercept
    AtA = np.einsum("npf,npg->pfg", A, A) + R[None]
    preds = []
    for v in range(4):
        Aty = np.einsum("npf,np->pf", A, Ytr[..., v].reshape(n, H * W))
        coef = np.linalg.solve(AtA, Aty[..., None])[..., 0]  # (p,F)
        preds.append(np.einsum("npf,pf->np", B, coef).reshape(len(Fva), H, W))
    return np.stack(preds, -1)


F = features(G, t)


def pca_feats(X, tr_mask, k):
    Z = X.reshape(len(X), -1)
    mu, sd = Z[tr_mask].mean(0), Z[tr_mask].std(0) + 1e-6
    Z = (Z - mu) / sd
    _, _, Vt = np.linalg.svd(Z[tr_mask], full_matrices=False)
    return Z @ Vt[:k].T
for name, (tr, va) in splits(t).items():
    res = {}
    clim = np.stack([Ytr[tr][h[tr] == k].mean(0) for k in range(24)])
    res["climatology"] = clim[h[va]]
    res["gfs_interp"] = G[va]
    bias = np.stack([(Ytr[tr] - G[tr])[h[tr] == k].mean(0) for k in range(24)])
    res["gfs+bias(hour,cell)"] = G[va] + bias[h[va]]
    for lam in (1.0, 30.0, 300.0):
        res[f"ridge_mos lam={lam}"] = ridge_fit_predict(F[tr], Ytr[tr], F[va], lam)
    for k in (8, 24):
        P = pca_feats(Xtr, tr, k).astype(np.float32)
        Fp = np.concatenate([F[..., :-1], np.broadcast_to(P[:, None, None, :], F.shape[:3] + (k,)), F[..., -1:]], -1)
        for lam in (30.0, 300.0):
            res[f"ridge_mos+pca{k} lam={lam}"] = ridge_fit_predict(Fp[tr], Ytr[tr], Fp[va], lam)
        del Fp
    print(f"== {name}: train {tr.sum()} val {va.sum()}")
    for k, p in res.items():
        s, r = score(p, Ytr[va], t[va])
        print(f"  {k:28s} {s:.4f} {r}")
