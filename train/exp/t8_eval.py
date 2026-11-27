"""T8: measure on V1 (June) and VM (May), with the official metric, against the matching plain ensemble:
 (a) pseudo-label members added, (b) per-pixel linear wind (U,V) map at 00 UTC fitted on training hours only,
 (c) the ConvLSTM as an extra member.  Equal-weight means only; the 00 UTC wind map is fitted on the fold's
 training hours (never on validation labels, never on the leaderboard).

  python train/exp/t8_eval.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from common import load, splits, score, hours, gfs_to_wrf, lag_index, C, VARS

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")

# V1/VM analogues of the ens20 full-data members (same configurations, trained without the fold)
BASE = {
    "V1": ["B_lag5_bias", "B_s1", "B_s2", "E_lag7_bias", "B_drop2", "B_w64", "W64_lr1e3", "W64_lr1e3_s1",
           "TH_v1", "HD_v1", "DO_v1", "NL_v1", "ALL_v1", "SW2_v1", "M_v1"],
    "VM": ["B_vm", "TH_vm", "HD_vm", "DO_vm", "NL_vm", "ALL_vm"],
}
PSEUDO = {"V1": ["P_v1", "P_s1", "P_s2"], "VM": []}     # no VM pseudo-label twin exists
CLSTM = {"V1": ["CL_v1"], "VM": ["CL_vm"]}


def wind_map(Xg, t, Y, fit, lags=(0,)):
    """Per-pixel ridge of WRF U,V on interpolated GFS U,V (at the given lags) using 00 UTC samples in `fit`.
    Returns a function that predicts U,V (n,70,35,2) for (Xg_new, t_new)."""
    def feats(Xg_, t_):
        li = lag_index(t_, list(lags))
        f = [Xg_[li[:, j]][..., 2:4] for j in range(len(lags))]
        f = np.concatenate(f, -1)                                   # (n,70,35,2L)
        return np.concatenate([np.ones(f.shape[:-1] + (1,), np.float32), f], -1)
    F_all = feats(Xg, t)
    m = fit & (hours(t) == 0)
    F = F_all[m].reshape(m.sum(), -1, F_all.shape[-1]).astype(np.float64)      # (n,P,k)
    T = Y[m][..., 2:4].reshape(m.sum(), -1, 2).astype(np.float64)              # (n,P,2)
    A = np.einsum("npi,npj->pij", F, F) + 1e-3 * m.sum() * np.eye(F.shape[-1])[None]
    A[:, 0, 0] -= 1e-3 * m.sum()                                                # no penalty on the intercept
    B = np.einsum("npi,npo->pio", F, T)
    W = np.linalg.solve(A, B)                                                   # (P,k,2)

    def predict(Xg_, t_):
        Fn = feats(Xg_, t_)
        return np.einsum("nrci,rcio->nrco", Fn, W.reshape(Fn.shape[1], Fn.shape[2], -1, 2)).astype(np.float32)
    return predict


def apply_fix(P, t, lin, alpha):
    """At 00 UTC replace U,V by (1-alpha)*ensemble + alpha*linear map."""
    P = P.copy()
    m = hours(t) == 0
    P[m, ..., 2:4] = (1 - alpha) * P[m, ..., 2:4] + alpha * lin[m]
    return P


def mean_of(names):
    P = None
    for n in names:
        x = np.load(f"{D}/{n}_val.npy").astype(np.float32)
        P = x if P is None else P + x
    P /= len(names)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def fmt(P, Y, tv):
    s, r = score(P, Y, tv)
    rr = {v: round(float(r[v] / C[k]), 4) for k, v in enumerate(VARS)}
    return s, rr


if __name__ == "__main__":
    d = load()
    Xg = gfs_to_wrf(d["Xtr"], d)
    t, Y = d["ttr"], d["Ytr"]
    for fold in ("V1", "VM"):
        tr, va = splits(t)[fold]
        tv, Yv = t[va], Y[va]
        base = mean_of(BASE[fold])
        s0, r0 = fmt(base, Yv, tv)
        print(f"\n== {fold}  baseline E{len(BASE[fold])}: {s0:.5f} r={r0}")
        rows = []
        for n in BASE[fold] + PSEUDO[fold] + CLSTM[fold]:
            rows.append((n, fmt(mean_of([n]), Yv, tv)[0]))
        print("singles:", ", ".join(f"{n} {s:.4f}" for n, s in rows))
        if PSEUDO[fold]:
            for k in (2, len(PSEUDO[fold])):
                P = mean_of(BASE[fold] + PSEUDO[fold][:k])
                s, r = fmt(P, Yv, tv)
                print(f"(a) +{k} pseudo {PSEUDO[fold][:k]}: {s:.5f} ({s - s0:+.5f}) r={r}")
        else:
            print("(a) no pseudo-label members exist for this fold")
        P = mean_of(BASE[fold] + CLSTM[fold])
        s, r = fmt(P, Yv, tv)
        print(f"(c) +ConvLSTM {CLSTM[fold]}: {s:.5f} ({s - s0:+.5f}) r={r}")
        m0 = hours(tv) == 0
        for lags in ((0,), (-1, 0, 1)):
            lin = wind_map(Xg, t, Y, tr, lags)(Xg[va], tv)
            # 00 UTC only diagnostics: r for U,V of the ensemble vs the linear map
            e = np.sqrt(((base[m0][..., 2:4] - Yv[m0][..., 2:4]) ** 2).mean((0, 1, 2))) / C[2:4]
            l = np.sqrt(((lin[m0] - Yv[m0][..., 2:4]) ** 2).mean((0, 1, 2))) / C[2:4]
            print(f"(b) lags={lags} 00UTC r(U,V): ensemble {e.round(4)} linear {l.round(4)}")
            for alpha in (0.5, 1.0):
                s, r = fmt(apply_fix(base, tv, lin, alpha), Yv, tv)
                print(f"(b)   alpha={alpha}: {s:.5f} ({s - s0:+.5f}) r={r}")
            if lags == (0,):   # C2 analogue: ensemble + ConvLSTM, then the 00 UTC wind fix (alpha 0.5)
                P = apply_fix(mean_of(BASE[fold] + CLSTM[fold]), tv, lin, 0.5)
                s, r = fmt(P, Yv, tv)
                print(f"(b+c) +ConvLSTM +fix alpha=0.5: {s:.5f} ({s - s0:+.5f}) r={r}")
