"""T21: cross-fitted scores of the C12 candidates vs the C11b analog (V1 = June, VM = May).

Every candidate = (1 - sum w) * ens + sum_f w_f * family_f, then the 00 UTC wind fix (alpha 0.5, t8_eval.wind_map
fitted on the fold's training hours).  One shared weight per added family (same for RH, T, U, V), fitted on the
OTHER fold (V1 <- VM, VM <- V1) by maximizing the official score of blend+fix on the scored hours (grid step 0.01).
Because the fix is affine and the weights sum to 1, fix(blend) = blend(fix(members)), so the score of any weight
vector is exact from the per-variable error Gram matrices of the fixed members (fam_eval.gram / score_w).

Families (a family made of several members is their equal mean, i.e. one ridge member):
  C11b analog : FBn3
  C12a        : mean(FBn3, FBn3i)
  C12b        : FBn5 / FBn5i (each that has both V1 and VM predictions)
  C12c        : best ridge family above (by the fold-mean cross-fitted score) + FA2 (mean of its seeds)
Also reported (diagnostic only): every candidate at the fixed ridge weight 0.18 that the build would use.

  python train/exp/fam2/t21_eval.py --json train/exp/out/fam2/t21_eval.json
"""
import argparse, glob, itertools, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
from common import load, splits, gfs_to_wrf, C
from t8_eval import BASE, wind_map, apply_fix, mean_of
from fam_eval import member, gram, score_w, OUT, TAG

BAR = 0.0015
W_RIDGE_BUILD = 0.18


def have(prefix):
    return all(glob.glob(f"{OUT}/{prefix}_{TAG[f]}_val.npy") or glob.glob(f"{OUT}/{prefix}_{TAG[f]}_s*_val.npy")
               for f in ("V1", "VM"))


def grid(k, step=0.01):
    """All k-vectors of non-negative family weights with sum <= 1."""
    g = np.arange(0, 1 + 1e-9, step)
    return np.array([w for w in itertools.product(g, repeat=k) if sum(w) <= 1 + 1e-9])


def scores(G, Wf):
    """Official score for each row of family weights Wf (K, k); ens weight = 1 - sum."""
    W = np.concatenate([1 - Wf.sum(1, keepdims=True), Wf], 1)                   # (K, 1+k)
    r = np.sqrt(np.einsum("ki,vij,kj->kv", W, G, W)) / C
    return 1 - r.mean(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.json:
        assert not os.path.exists(a.json), f"{a.json} exists"
    fams = {"C11b_analog": ["FBn3"], "C12a": ["FBn3", "FBn3i"]}
    for m in ("FBn5", "FBn5i"):
        if have(m):
            fams[f"C12b_{m}"] = [m]
    d = load()
    Xg = gfs_to_wrf(d["Xtr"], d)
    t, Y = d["ttr"], d["Ytr"]
    names = sorted({m for v in fams.values() for m in v} | {"FA2"})
    G, base = {}, {}
    for fold in ("V1", "VM"):
        tr, va = splits(t)[fold]
        tv, Yv = t[va], Y[va]
        lin = wind_map(Xg, t, Y, tr, (0,))(Xg[va], tv)
        P = {"ens": mean_of(BASE[fold])}
        for n in names:
            P[n] = member(n, fold)[0]
        for f, ms in fams.items():
            if len(ms) > 1:
                x = sum(P[m] for m in ms) / len(ms)
                P["+".join(ms)] = x
        keys = list(P)
        Fx = {k: apply_fix(P[k], tv, lin, 0.5) for k in keys}
        Gm = gram([Fx[k] for k in keys], Yv, tv)
        G[fold] = (keys, Gm)
        base[fold] = float(scores(Gm[:, :1, :1], np.zeros((1, 0)))[0])           # ens + fix (C1 analog)
        del P, Fx

    def sub(fold, cols):
        keys, Gm = G[fold]
        ix = [0] + [keys.index(c) for c in cols]
        return Gm[:, ix][:, :, ix]

    def xfit(cols):
        out = {}
        Wf = grid(len(cols))
        for fold, other in (("V1", "VM"), ("VM", "V1")):
            w = Wf[scores(sub(other, cols), Wf).argmax()]
            out[fold] = {"w_fitted_on_other": w.round(2).tolist(), "score": float(scores(sub(fold, cols), w[None])[0]),
                         "w_infold": Wf[scores(sub(fold, cols), Wf).argmax()].round(2).tolist()}
        return out

    res = {"C1_analog(ens+fix)": base, "cands": {}}
    for f, ms in fams.items():
        col = "+".join(ms)
        r = xfit([col])
        for fold in ("V1", "VM"):
            r[fold]["score_at_w0.18"] = float(scores(sub(fold, [col]), np.array([[W_RIDGE_BUILD]]))[0])
        res["cands"][f] = {"families": [col], **r}
    ridge = [f for f in fams]
    best = max(ridge, key=lambda f: np.mean([res["cands"][f][k]["score"] for k in ("V1", "VM")]))
    for f in ridge:                                   # C12c = best base + FA2; the other bases are diagnostics
        col = res["cands"][f]["families"][0]
        key = "C12c" if f == best else f"diag_{f}+FA2"
        res["cands"][key] = {"families": [col, "FA2"], "ridge_base": f, **xfit([col, "FA2"])}
    ref = res["cands"]["C11b_analog"]
    for f, r in res["cands"].items():
        r["delta_vs_C11b_analog"] = {k: r[k]["score"] - ref[k]["score"] for k in ("V1", "VM")}
        r["pass"] = f != "C11b_analog" and not f.startswith("diag_") and min(r["delta_vs_C11b_analog"].values()) >= BAR
    print(f"C1 analog (ens+fix): V1 {base['V1']:.5f}  VM {base['VM']:.5f}")
    for f, r in res["cands"].items():
        print(f"{f:14s} {'+'.join(r['families']):18s} V1 {r['V1']['score']:.5f} ({r['delta_vs_C11b_analog']['V1']:+.5f}) "
              f"w {r['V1']['w_fitted_on_other']} | VM {r['VM']['score']:.5f} ({r['delta_vs_C11b_analog']['VM']:+.5f}) "
              f"w {r['VM']['w_fitted_on_other']} | in-fold w V1 {r['V1']['w_infold']} VM {r['VM']['w_infold']}"
              + (f" | @0.18 V1 {r['V1']['score_at_w0.18']:.5f} VM {r['VM']['score_at_w0.18']:.5f}"
                 if "score_at_w0.18" in r["V1"] else "") + f" | pass {r['pass']}")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1, default=float)
