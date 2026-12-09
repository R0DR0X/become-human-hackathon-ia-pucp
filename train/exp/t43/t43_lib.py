"""T43 shared evaluation helpers: the C17b analog per fold (reusing train/exp/t41/t41_eval.py), direct per-day scoring,
paired day bootstrap (train/exp/t25/fitter.py), 5-day blocks, and the per-lever variants.

Everything works on the SCORED validation rows only (hours % 3 == 0, validation order).  Variants change only the
rows at 03..21 UTC; the 00 UTC rows are the C17b analog's (ens/zoo5/LGBr blend with the 00 UTC model, C13h alphas).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "t41"), os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."),
                os.path.join(HERE, "..", "t25")]
import numpy as np
from scipy.ndimage import gaussian_filter
from common import load, splits, hours, VARS, C as CNORM
from t8_eval import BASE, mean_of
import fitter as F
import t41_eval as T41

OUTD = os.path.normpath(os.path.join(HERE, "..", "out"))
FOLDS = ("V1", "VM")
Z5 = T41.Z5
Z8 = ["HLa", "HLb", "HLc5", "HLd_tau30", "HLg_lag6", "GLtau30", "HLf_lag0"]
PV = T41.PV                                         # per-variable [ens, zoo, LGBr] weights of C17b
A13 = np.load(f"{OUTD}/t25/t25_eval_v2_coef.npz")["C13h|fitV1"][0, :, 2]
BAR, BAR_P5 = 0.001, 0.0
_D = {}


def data():
    if "d" not in _D:
        _D["d"] = load()
    return _D["d"]


def clip_rh(P):
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def fold_base(fold):
    """Scored-row arrays of one fold: t, Y, hours, the members and the C17b-analog final prediction."""
    d = data()
    t, Y = d["ttr"], d["Ytr"]
    _, va = splits(t)[fold]
    tv = t[va]
    ms = hours(tv) % 3 == 0
    tag = fold.lower()
    fb = {"fold": fold, "t": tv[ms], "Y": Y[va][ms], "ms": ms, "h": hours(tv[ms])}
    fb["ens"] = mean_of(BASE[fold])[ms]
    fb["LGBr"] = T41.clipped(f"{OUTD}/t22b/LGBr_{tag}_val.npy")[ms]
    fb["m"] = {n: np.load(f"{OUTD}/t29/m_{n}_{fold}.npy")[ms].astype(np.float32) for n in Z8}
    fb["zoo5"] = zoo_mean(fb["m"], Z5)
    fb["zoo8"] = clip_rh(np.load(f"{OUTD}/t29/zoo8_{fold}.npy")[ms].astype(np.float32))
    fb["H0"] = np.load(f"{OUTD}/t25/H00_{fold}_val.npy")[ms].astype(np.float32)
    m0 = fb["h"] == 0
    C = T41.coef([[e, 0.0, z, l] for e, z, l in PV.values()], A13)
    _, fb["Q"] = T41.materialize([fb["ens"], fb["zoo8"], fb["zoo5"], fb["LGBr"]], fb["H0"], C, m0)
    fb["oth"] = ~m0
    return fb


def zoo_mean(m, names):
    """Equal mean of float32 members (as t41_eval.zoo5 / zoo.zoo8 without FBn3), RH clipped."""
    P = sum(m[n] for n in names) / np.float32(len(names))
    return clip_rh(P)


def blend(fb, W, members):
    """Final prediction: the C17b analog at 00 UTC, sum_i W[v][i] * members[i] at 03..21 UTC, RH clipped."""
    Q = fb["Q"].copy()
    o = fb["oth"]
    W = np.asarray(W, np.float32)
    assert W.shape == (4, len(members)) and np.allclose(W.sum(1), 1)
    Q[o] = sum(members[i][o] * W[:, i] for i in range(len(members)))
    return clip_rh(Q)


def w_c17b():
    return [list(v) for v in PV.values()]                            # [ens, zoo, LGBr] per variable


def day_sse(Q, fb):
    """Per-day SSE (D, 4) and per-day pixel counts (D,) over the scored rows (same as fitter.fold_stats)."""
    day = np.array([s[:8] for s in fb["t"]])
    days = sorted(set(day))
    sse = np.zeros((len(days), 4))
    nd = np.zeros(len(days))
    for a, dd in enumerate(days):
        k = day == dd
        sse[a] = ((Q[k].astype(np.float64) - fb["Y"][k]) ** 2).sum((0, 1, 2))
        nd[a] = k.sum() * Q.shape[1] * Q.shape[2]
    return sse, nd, days


def score_of(sse, nd):
    r = np.sqrt(sse.sum(0) / nd.sum()) / CNORM
    return float(1 - r.mean()), r


def compare(sse, sse_ref, nd, days):
    """Gain vs the reference, per-variable r, bootstrap and 5-day blocks."""
    s, r = score_of(sse, nd)
    sr, rr = score_of(sse_ref, nd)
    blk = [(b0, b1, round(x - y, 5)) for (b0, b1, x), (_, _, y)
           in zip(T41.blocks(sse, nd, days), T41.blocks(sse_ref, nd, days))]
    return {"score": s, "r_RH_T_U_V": r.round(5).tolist(), "gain": s - sr, "dr": (r - rr).round(5).tolist(),
            "boot": F.paired_day_bootstrap(sse, sse_ref, nd, k=10, draws=10000, seed=0), "blocks": blk}


def passes(res):
    return bool(all(res[f]["gain"] >= BAR and res[f]["boot"]["p5"] > BAR_P5 for f in FOLDS))


def shrink(Q, oth, h, sigma, gamma, M=None):
    """T43b: at the rows `oth` (03..21 UTC), M + coarse + gamma_v * fine, where M = per-(hour, pixel) mean of Q over the
    rows (the period's own prediction; no labels) unless given, A = Q - M, coarse = 2-D Gaussian filter (sigma pixels,
    scipy 'reflect' edges) of A per frame and variable, fine = A - coarse.  gamma: (4,).  RH clipped."""
    out = Q.copy()
    g = np.asarray(gamma, np.float32)
    for hh in np.unique(h[oth]):
        k = np.flatnonzero(oth & (h == hh))
        Mh = Q[k].mean(0) if M is None else M[hh]
        A = Q[k] - Mh
        fine = A - gaussian_filter(A, sigma=(0, sigma, sigma, 0))
        out[k] = Q[k] - (1 - g) * fine
    return clip_rh(out)


def fmt(name, res):
    return (f"{name:28s} " + " | ".join(
        f"{f} {res[f]['score']:.5f} {res[f]['gain']:+.5f} p05 {res[f]['boot']['p5']:+.5f} "
        f"P>0 {res[f]['boot']['P(diff>0)']:.3f} dr {res[f]['dr']}" for f in FOLDS))
