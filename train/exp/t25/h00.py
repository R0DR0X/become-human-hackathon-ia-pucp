"""T25: 00 UTC cold-start model (port of the T24 E1 scripts /tmp/t24-e1/c_h00.py, g_h00b.py, j_xfit.py).

WRF is a series of independent 24 h cold-start runs from 00 UTC, so the 00 UTC frame is the initial condition and is
almost exactly a function of GFS at lag 0 (odd/tasks/model-iteration.md L54).  Per WRF pixel and per variable v, a
ridge fitted ONLY on 00 UTC frames:

  inputs  = the 4 bilinearly interpolated GFS variables (common.gfs_to_wrf) at lag 0
            + the raw 3x3 GFS cells of the same variable v around the nearest GFS cell (edge cells repeated), lag 0
            [+ for RH, optional vapour-pressure inputs (rh_phys): e = RH * es(T) / 100, es(T), RH^2 / 100 and the raw
             3x3 GFS T cells]
  scaling = per-pixel standardization with the fit rows' mean / std (+1e-6); target centred on its per-pixel mean
            (the intercept is not penalized)
  ridge   = lambda = lam * n_fit (default lam 0.01), solved per pixel in float64
  output  = (n, 70, 35, 4); RH clipped to [0, 100]

  m = fit_h00(d, Xg, rows)                # rows: indices (or mask) of training 00 UTC frames
  P = predict_h00(m, d["Xte"], Xgte)      # predicts every frame given (meaningful at 00 UTC only)
  save_h00(m, path) / load_h00(path)      # npz with mu, sd, ym, W per variable (for the notebook, T26)
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np


def es(T):
    """Saturation vapour pressure (hPa) of T in K (Bolton 1980)."""
    return 6.112 * np.exp(17.67 * (T - 273.15) / (T - 29.65))


def nearest_cells(d):
    """Nearest GFS row per WRF row and nearest GFS column per WRF column."""
    gi = np.abs(d["wlat"][:, None] - d["glat"][None]).argmin(1)
    gj = np.abs(d["wlon"][:, None] - d["glon"][None]).argmin(1)
    return gi, gj


def nbr(X, v, gi, gj, size=3):
    """Raw GFS cells of variable v in a size x size block around the nearest cell: (n,17,13,4) -> (n,70,35,size^2)."""
    h = size // 2
    return np.stack([X[:, np.clip(gi + a, 0, X.shape[1] - 1)][:, :, np.clip(gj + b, 0, X.shape[2] - 1), v]
                     for a in range(-h, h + 1) for b in range(-h, h + 1)], -1)


def features(X, Xg, v, gi, gj, rh_phys=False):
    """Feature tensor (n,70,35,k) float64 for variable v; X raw GFS (n,17,13,4), Xg interpolated GFS (n,70,35,4)."""
    F = [Xg, nbr(X, v, gi, gj)]
    if rh_phys and v == 0:
        e_s = es(Xg[..., 1])
        F += [(Xg[..., 0] * e_s / 100)[..., None], e_s[..., None], (Xg[..., 0] ** 2 / 100)[..., None],
              nbr(X, 1, gi, gj)]
    return np.concatenate(F, -1).astype(np.float64)


def fit_h00(d, Xg, rows, lam=0.01, rh_phys=False, X=None, Y=None):
    """Fit the per-pixel ridges on the training frames `rows` (00 UTC frames of the fold's training days).
    X / Y default to d["Xtr"] / d["Ytr"]; Xg must be gfs_to_wrf(X)."""
    X = d["Xtr"] if X is None else X
    Y = d["Ytr"] if Y is None else Y
    rows = np.flatnonzero(rows) if np.asarray(rows).dtype == bool else np.asarray(rows)
    gi, gj = nearest_cells(d)
    m = {"lam": lam, "rh_phys": rh_phys, "gi": gi, "gj": gj, "n_fit": len(rows)}
    for v in range(4):
        F = features(X[rows], Xg[rows], v, gi, gj, rh_phys)
        y = Y[rows][..., v].astype(np.float64)
        mu, sd = F.mean(0), F.std(0) + 1e-6
        A = (F - mu) / sd
        ym = y.mean(0)
        n, k = len(rows), A.shape[-1]
        W = np.linalg.solve(np.einsum("nrci,nrcj->rcij", A, A) + lam * n * np.eye(k),
                            np.einsum("nrci,nrc->rci", A, y - ym)[..., None])[..., 0]
        m[f"mu{v}"], m[f"sd{v}"], m[f"ym{v}"], m[f"W{v}"] = mu, sd, ym, W
    return m


def predict_h00(m, X, Xg):
    """Predict all 4 variables for the frames given (n,70,35,4) float32; RH clipped to [0, 100]."""
    out = []
    for v in range(4):
        B = (features(X, Xg, v, m["gi"], m["gj"], m["rh_phys"]) - m[f"mu{v}"]) / m[f"sd{v}"]
        out.append(m[f"ym{v}"] + np.einsum("nrci,rci->nrc", B, m[f"W{v}"]))
    P = np.stack(out, -1).astype(np.float32)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def save_h00(m, path):
    assert not os.path.exists(path), f"{path} exists"
    np.savez(path, **{k: np.asarray(v) for k, v in m.items()})


def load_h00(path):
    z = np.load(path)
    m = {k: z[k] for k in z.files}
    m["lam"], m["rh_phys"], m["n_fit"] = float(m["lam"]), bool(m["rh_phys"]), int(m["n_fit"])
    return m
