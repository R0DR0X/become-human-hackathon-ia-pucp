"""T22b: cross-fitted blend gain of the LightGBM member over the C11b analog (T21 protocol, V1 = June, VM = May).

Members per fold: ens = equal mean of t8_eval.BASE[fold]; FBn3 = fam_eval.member("FBn3", fold); X = the T22b LightGBM
member (train/exp/out/t22b/<X>_{v1,vm}_val.npy).  Every member gets the 00 UTC wind fix (alpha 0.5, t8_eval.wind_map
fitted on the fold's training hours) before blending, so the fix is inside the weight objective (fix is affine and
weights sum to 1).  Scores are exact from the per-variable error Gram matrices on the scored hours.

Reported for each X (every weight fitted on the OTHER fold unless marked in-fold):
  ref_C11b      ens + FBn3, one shared weight (T21 C11b analog; must reproduce V1 0.47700 / VM 0.42776)
  ref_pervar    ens + FBn3, per-variable weights (isolates what per-variable weights alone give)
  shared        ens + FBn3 + X, one shared weight pair (T21 style)
  pervar        ens + FBn3 + X, per-variable weight triples (primary, as the task asks)
  hybrid        ens + FBn3 + X, one shared ridge weight (as C11b) + per-variable X weights, fitted jointly
  swap_shared   ens + X, shared weight (X instead of the ridge)
  fixed_r20_xW  fixed weights ridge 0.20, X W in (0.05, 0.10), ens the rest (E5: cross-fitting penalises families
                that need a different weight per fold); fixed_r20 = ridge 0.20 alone
Pass (reported for each cross-fitted scheme shared / pervar / hybrid): >= +0.0015 on BOTH folds vs ref_C11b.

  python train/exp/t22b/t22b_eval.py --members LGBr LGBb --json train/exp/out/t22b/t22b_eval.json
"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "fam2"))
import numpy as np
from common import load, splits, score, gfs_to_wrf, C, VARS
from t8_eval import BASE, wind_map, apply_fix, mean_of
from fam_eval import member, gram, score_w, fit_w
from t21_eval import grid, scores

OUT = os.path.join(HERE, "..", "out", "t22b")
TAG = {"V1": "v1", "VM": "vm"}
BAR = 0.0015
REF = {"V1": 0.47700, "VM": 0.42776}


def load_x(name, fold):
    """A member name, or 'A+B' = the equal mean of members A and B."""
    ps = name.split("+")
    P = sum(np.load(f"{a.dir}/{n}_{TAG[fold]}_val.npy").astype(np.float32) for n in ps) / len(ps)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def r_of(G, W):
    """Per-variable RMSE / C of the blend with per-variable weights W (4, M)."""
    return np.sqrt(np.einsum("vi,vij,vj->v", W, G, W)) / C


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="+", default=["LGBr", "LGBb"])
    ap.add_argument("--json")
    ap.add_argument("--dir", default=OUT, help="directory of the member _val.npy files")
    a = ap.parse_args()
    if a.json:
        assert not os.path.exists(a.json), f"{a.json} exists"
    d = load()
    Xg = gfs_to_wrf(d["Xtr"], d)
    t, Y = d["ttr"], d["Ytr"]
    G, alone = {}, {}
    keys = ["ens", "FBn3"] + a.members
    for fold in ("V1", "VM"):
        tr, va = splits(t)[fold]
        tv, Yv = t[va], Y[va]
        lin = wind_map(Xg, t, Y, tr, (0,))(Xg[va], tv)
        Fx = []
        alone[fold] = {}
        for k in keys:
            P = mean_of(BASE[fold]) if k == "ens" else member("FBn3", fold)[0] if k == "FBn3" else load_x(k, fold)
            s, r = score(P, Yv, tv)
            alone[fold][k] = {"score_nofix": s, "rmse_nofix": {v: float(x) for v, x in r.items()}}
            Fx.append(apply_fix(P, tv, lin, 0.5))
            del P
        G[fold] = gram(Fx, Yv, tv)
        for i, k in enumerate(keys):
            alone[fold][k]["r_fix"] = (np.sqrt(G[fold][:, i, i]) / C).round(5).tolist()
        del Fx

    def sub(fold, cols):
        ix = [keys.index(c) for c in ["ens"] + cols]
        return G[fold][:, ix][:, :, ix]

    def shared(cols):
        Wf = grid(len(cols))
        out = {}
        for fold, other in (("V1", "VM"), ("VM", "V1")):
            w = Wf[scores(sub(other, cols), Wf).argmax()]
            W = np.repeat(np.concatenate([[1 - w.sum()], w])[None], 4, 0)
            out[fold] = {"score": float(score_w(sub(fold, cols), W)), "w": W[0].round(2).tolist(),
                         "r": r_of(sub(fold, cols), W).round(5).tolist(),
                         "w_infold": Wf[scores(sub(fold, cols), Wf).argmax()].round(2).tolist()}
        return out

    def pervar(cols):
        out = {}
        for fold, other in (("V1", "VM"), ("VM", "V1")):
            W = fit_w(sub(other, cols))                       # (4, 1+k): columns ens, cols...
            Wi = fit_w(sub(fold, cols))
            out[fold] = {"score": float(score_w(sub(fold, cols), W)), "w": W.round(2).tolist(),
                         "r": r_of(sub(fold, cols), W).round(5).tolist(), "w_infold": Wi.round(2).tolist(),
                         "score_infold_oracle": float(score_w(sub(fold, cols), Wi))}
        return out

    def hybrid(x, step=0.01):
        g = np.arange(0, 1 + 1e-9, step)
        out = {}

        def fit(fold):
            Gm = sub(fold, ["FBn3", x])
            best = None
            for wr in g:
                wx = g[g <= 1 - wr + 1e-9]
                W = np.stack([1 - wr - wx, np.full_like(wx, wr), wx], 1)          # (K, 3)
                rv = np.sqrt(np.einsum("ki,vij,kj->vk", W, Gm, W)) / C[:, None]   # (4, K)
                j = rv.argmin(1)
                sc = 1 - rv[range(4), j].mean()
                if best is None or sc > best[0]:
                    best = (sc, W[j])
            return best[1]
        for fold, other in (("V1", "VM"), ("VM", "V1")):
            W = fit(other)
            out[fold] = {"score": float(score_w(sub(fold, ["FBn3", x]), W)), "w": W.round(2).tolist(),
                         "r": r_of(sub(fold, ["FBn3", x]), W).round(5).tolist(), "w_infold": fit(fold).round(2).tolist()}
        return out

    def fixed(cols, w):
        W = np.repeat(np.array([[1 - sum(w)] + list(w)]), 4, 0)
        return {f: {"score": float(score_w(sub(f, cols), W)), "r": r_of(sub(f, cols), W).round(5).tolist(),
                    "w": W[0].round(2).tolist()} for f in ("V1", "VM")}

    res = {"alone": alone, "rows": {}}
    rows = res["rows"]
    rows["ref_C11b"] = shared(["FBn3"])
    rows["ref_pervar"] = pervar(["FBn3"])
    rows["fixed_r20"] = fixed(["FBn3"], [0.20])
    for x in a.members:
        rows[f"{x}:shared"] = shared(["FBn3", x])
        rows[f"{x}:pervar"] = pervar(["FBn3", x])
        rows[f"{x}:hybrid"] = hybrid(x)
        rows[f"{x}:swap_shared"] = shared([x])
        for wx in (0.05, 0.10):
            rows[f"{x}:fixed_r20_x{wx:.2f}"] = fixed(["FBn3", x], [0.20, wx])
    curve = {}
    for x in a.members:                         # diagnostic: fixed-weight grid (ridge w_r, member w_x), ens the rest
        for wr in (0.10, 0.15, 0.20, 0.25):
            for wx in np.arange(0, 0.501, 0.05):
                curve[f"{x}|r{wr:.2f}|x{wx:.2f}"] = {f: float(score_w(sub(f, ["FBn3", x]), np.repeat(
                    np.array([[1 - wr - wx, wr, wx]]), 4, 0))) for f in ("V1", "VM")}
    res["curve_fixed_weights"] = curve
    ref = rows["ref_C11b"]
    for k, r in rows.items():
        r["delta_vs_C11b_analog"] = {f: r[f]["score"] - ref[f]["score"] for f in ("V1", "VM")}
        r["delta_r_vs_C11b_analog"] = {f: (np.array(r[f]["r"]) - np.array(ref[f]["r"])).round(5).tolist()
                                       for f in ("V1", "VM")}
    for x in a.members:
        for sch in ("shared", "pervar", "hybrid"):
            rows[f"{x}:{sch}"]["pass"] = min(rows[f"{x}:{sch}"]["delta_vs_C11b_analog"].values()) >= BAR
    res["ref_check"] = {f: round(ref[f]["score"], 5) for f in ("V1", "VM")}
    print("ref check (expect V1 0.47700 / VM 0.42776):", res["ref_check"])
    print("\nalone (with fix) r = RMSE/C [RH, T, U, V]")
    for k in keys:
        print(f"  {k:6s} V1 {alone['V1'][k]['score_nofix']:.5f} {alone['V1'][k]['r_fix']}  "
              f"VM {alone['VM'][k]['score_nofix']:.5f} {alone['VM'][k]['r_fix']}")
    print()
    for k, r in rows.items():
        dl = r["delta_vs_C11b_analog"]
        print(f"{k:24s} V1 {r['V1']['score']:.5f} ({dl['V1']:+.5f}) dr {r['delta_r_vs_C11b_analog']['V1']} w {r['V1']['w']}"
              f" | VM {r['VM']['score']:.5f} ({dl['VM']:+.5f}) dr {r['delta_r_vs_C11b_analog']['VM']} w {r['VM']['w']}"
              + (f" | PASS {r['pass']}" if "pass" in r else ""))
    print("\nfixed-weight curve, delta vs ref_C11b (V1 / VM) and vs fixed_r20 (V1 / VM):")
    f20 = rows["fixed_r20"]
    for k, v in curve.items():
        if k.split("|")[1] in ("r0.15", "r0.20"):
            print(f"  {k:22s} {v['V1'] - ref['V1']['score']:+.5f} / {v['VM'] - ref['VM']['score']:+.5f}   "
                  f"{v['V1'] - f20['V1']['score']:+.5f} / {v['VM'] - f20['VM']['score']:+.5f}")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1, default=float)
