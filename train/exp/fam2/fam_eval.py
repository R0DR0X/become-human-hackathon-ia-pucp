"""T13: score family A / family B alone and blended with the U-Net ensemble baselines on V1 (June) and VM (May).

Baselines = t8_eval.BASE (V1 15 members 0.47416, VM 6 members 0.41669), equal-weight mean.  Blends:
  equal  : equal weights over the blended members
  xfit   : per-variable non-negative weights summing to 1, fitted on the OTHER fold (V1 -> VM, VM -> V1) by
           minimizing the scored-hour RMSE (exact via the error Gram matrix); never tuned on the leaderboard.
  xfit1  : same, one weight vector shared by the 4 variables (fitted on the other fold, official score).
  oracle : per-variable weights fitted on the same fold (diagnostic upper bound, not an honest estimate).
  python train/exp/fam2/fam_eval.py --a FA --b FB FBn FBn3 [--json train/exp/out/fam2/eval1.json]
Member names: <prefix>_v1_s<k> / <prefix>_vm_s<k> (all seeds found are averaged) or <prefix>_v1 / <prefix>_vm.
"""
import argparse, glob, itertools, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
from common import load, splits, score, scored, C, VARS
from t8_eval import BASE, mean_of

OUT = os.path.join(HERE, "..", "out", "fam2")
TAG = {"V1": "v1", "VM": "vm"}
MATCHED_V1 = ["W64_lr1e3", "TH_v1", "HD_v1", "DO_v1", "NL_v1", "ALL_v1"]   # V1 twins of BASE["VM"]


def member(prefix, fold):
    """Equal mean of every seed of a family member for this fold (or the single unseeded file)."""
    fs = sorted(glob.glob(f"{OUT}/{prefix}_{TAG[fold]}_s*_val.npy")) or [f"{OUT}/{prefix}_{TAG[fold]}_val.npy"]
    P = sum(np.load(f).astype(np.float32) for f in fs) / len(fs)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P, [os.path.basename(f)[:-8] for f in fs]


def gram(Ps, Y, t):
    """Per-variable error Gram matrices G[v, i, j] = mean over scored hours/pixels of e_i * e_j."""
    m = scored(t)
    E = [(P[m].astype(np.float64) - Y[m]) for P in Ps]
    return np.array([[[(E[i][..., v] * E[j][..., v]).mean() for j in range(len(Ps))] for i in range(len(Ps))]
                     for v in range(4)])


def score_w(G, W):
    """Official score of the blend with per-variable weights W (4, M) from the Gram matrices."""
    r = np.sqrt(np.einsum("vi,vij,vj->v", W, G, W)) / C
    return 1 - r.mean()


def fit_w(G, step=0.01):
    """Per-variable simplex weights minimizing RMSE (grid search; exact objective)."""
    M = G.shape[1]
    grid = [w for w in itertools.product(np.arange(0, 1 + 1e-9, step), repeat=M - 1) if sum(w) <= 1 + 1e-9]
    W = np.array([list(w) + [1 - sum(w)] for w in grid])                                   # (K, M)
    out = []
    for v in range(4):
        obj = np.einsum("ki,ij,kj->k", W, G[v], W)
        out.append(W[obj.argmin()])
    return np.array(out)


def fit_w1(G, step=0.01):
    """One weight vector shared by the 4 variables, maximizing the official score (grid search)."""
    M = G.shape[1]
    grid = [w for w in itertools.product(np.arange(0, 1 + 1e-9, step), repeat=M - 1) if sum(w) <= 1 + 1e-9]
    W = np.array([list(w) + [1 - sum(w)] for w in grid])
    r = np.sqrt(np.einsum("ki,vij,kj->kv", W, G, W)) / C
    return np.repeat(W[r.mean(1).argmin()][None], 4, 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="*", default=["FA"])
    ap.add_argument("--b", nargs="*", default=["FB"])
    ap.add_argument("--json")
    ap.add_argument("--matched", action="store_true",
                    help="diagnostic: V1 baseline = the 6 V1 twins of the VM members (same configs), not the 15")
    a = ap.parse_args()
    d = load()
    t, Y = d["ttr"], d["Ytr"]
    fam = a.a + a.b
    res, G = {}, {}
    for fold in ("V1", "VM"):
        va = splits(t)[fold][1]
        tv, Yv = t[va], Y[va]
        base_names = MATCHED_V1 if (a.matched and fold == "V1") else BASE[fold]
        Ps = {"ens": mean_of(base_names)}
        used = {"ens": base_names}
        for f in fam:
            Ps[f], used[f] = member(f, fold)
        names = list(Ps)
        G[fold] = gram([Ps[n] for n in names], Yv, tv)
        res[fold] = {"members": used, "alone": {n: score(Ps[n], Yv, tv)[0] for n in names}}
        res[fold]["alone_r"] = {n: (np.sqrt(G[fold][:, i, i]) / C).round(4).tolist() for i, n in enumerate(names)}
    names = ["ens"] + fam
    combos = [("ens", f) for f in fam] + [("ens",) + c for c in itertools.combinations(fam, 2)
                                          if c[0] in a.a and c[1] in a.b]
    print("\n== alone (official score, scored hours) and r = RMSE/C [RH, T, U, V]")
    for n in names:
        print(f"{n:6s} V1 {res['V1']['alone'][n]:.5f} {res['V1']['alone_r'][n]}  "
              f"VM {res['VM']['alone'][n]:.5f} {res['VM']['alone_r'][n]}")
    rows = []
    print("\n== blends: gain vs the ensemble baseline (bar: >= +0.003 on BOTH folds)")
    for cmb in combos:
        ix = [names.index(n) for n in cmb]
        row = {"blend": "+".join(cmb)}
        for fold, other in (("V1", "VM"), ("VM", "V1")):
            Gf, Go = G[fold][:, ix][:, :, ix], G[other][:, ix][:, :, ix]
            base = res[fold]["alone"]["ens"]
            We = np.full((4, len(ix)), 1 / len(ix))
            Wx = fit_w(Go)                                   # fitted on the other fold
            Wi = fit_w(Gf)                                   # in-fold oracle (diagnostic only)
            W1 = fit_w1(Go)                                  # one shared weight vector, fitted on the other fold
            row[fold] = {"equal": score_w(Gf, We) - base, "xfit": score_w(Gf, Wx) - base,
                         "oracle": score_w(Gf, Wi) - base, "xfit_w": Wx.round(2).tolist(),
                         "xfit1": score_w(Gf, W1) - base, "xfit1_w": W1[0].round(2).tolist()}
        row["pass_equal"] = min(row["V1"]["equal"], row["VM"]["equal"]) >= 0.003
        row["pass_xfit"] = min(row["V1"]["xfit"], row["VM"]["xfit"]) >= 0.003
        rows.append(row)
        print(f"{row['blend']:14s} equal V1 {row['V1']['equal']:+.5f} VM {row['VM']['equal']:+.5f} | "
              f"xfit V1 {row['V1']['xfit']:+.5f} VM {row['VM']['xfit']:+.5f} | oracle V1 {row['V1']['oracle']:+.5f} "
              f"VM {row['VM']['oracle']:+.5f} | xfit1 V1 {row['V1']['xfit1']:+.5f} VM {row['VM']['xfit1']:+.5f} "
              f"w1 {row['V1']['xfit1_w']}/{row['VM']['xfit1_w']} | w(V1<-VM) {row['V1']['xfit_w']} w(VM<-V1) {row['VM']['xfit_w']} "
              f"pass {row['pass_equal']}/{row['pass_xfit']}")
    if a.json:
        assert not os.path.exists(a.json), f"{a.json} exists"
        json.dump({"folds": res, "blends": rows}, open(a.json, "w"), indent=1, default=float)
