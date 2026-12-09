"""T22a: cross-fitted scores of the 3-member blend ens + FBn3 + X (X = a T22a member setting) vs the C11b analog.

Inputs: out/t22a/<prefix>_<fold>.npz from anen_grid.py / day_analog.py (base Gram G0 of [ens, FBn3] after the 00 UTC
fix, one Gram column (4,3) [e.ens, e.FBn3, e.e] per member setting).
Protocol (T21): one shared weight per member (same for RH, T, U, V), grid step 0.01; the member SETTING and the
weights are both chosen on the OTHER fold (V1 <- VM, VM <- V1) and scored on this fold.  Reported also:
  fixed ridge 0.20 : ridge weight fixed at 0.20 in both the reference and the candidate, X weight cross-fitted
  per-variable     : per-variable weights (diagnostic)
  in-fold oracle   : best setting and weights on the same fold (diagnostic upper bound, not honest)
  python train/exp/t22a/xfit.py --prefix grid_i --vm VM --json train/exp/out/t22a/xfit_i.json
"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from lib import scores, scores_pv, grid, OUT, C

BAR = 0.0015
W2 = grid(2)                                   # (K, 2) [w_FBn3, w_X]
W1 = np.round(np.arange(0, 1.0001, 0.01), 2)[:, None]


def g3(z, i):
    G = np.zeros((4, 3, 3))
    G[:, :2, :2] = z["G0"]
    c = z["cols"][i]
    G[:, 2, :] = c
    G[:, :, 2] = c
    return G


def load(prefix, fk):
    z = np.load(f"{OUT}/{prefix}_{fk}.npz")
    return {"G0": z["G0"], "cols": z["cols"], "keys": [str(k) for k in z["keys"]]}


def best_shared(G, W=W2):
    s = scores(G, W)
    return W[s.argmax()], float(s.max())


def best_pervar(G):
    W = np.concatenate([1 - W2.sum(1, keepdims=True), W2], 1)
    out = []
    for v in range(4):
        obj = np.einsum("ki,ij,kj->k", W, G[v], W)
        out.append(W2[obj.argmin()])
    return np.array(out)                                                # (4, 2)


def score_pervar(G, Wv):
    W = np.concatenate([1 - Wv.sum(1, keepdims=True), Wv], 1)          # (4,3)
    r = np.sqrt(np.einsum("vi,vij,vj->v", W, G, W)) / C
    return float(1 - r.mean()), r


def run(prefix, vm):
    Z = {"V1": load(prefix, "V1"), "VM": load(prefix, vm)}
    keys = Z["V1"]["keys"]
    assert keys == Z["VM"]["keys"]
    nk = len(keys)
    res = {"prefix": prefix, "vm_pool": vm, "ref": {}, "cand": {}}
    # reference: C11b analog, ridge weight fitted on the other fold
    for f, o in (("V1", "VM"), ("VM", "V1")):
        w, _ = best_shared(Z[o]["G0"], W1)
        res["ref"][f] = {"w_ridge_from_other": float(w[0]), "score": float(scores(Z[f]["G0"], w[None])[0]),
                         "score_w0.20": float(scores(Z[f]["G0"], np.array([[0.20]]))[0]),
                         "r_w0.20": scores_pv(Z[f]["G0"], np.array([[0.20]]))[0].round(4).tolist()}
    # per setting, per fold: best shared weights (fitted on that fold) and best X weight at ridge 0.20
    Wfix = np.array([[0.20, w] for w in np.arange(0, 0.8001, 0.01)])
    tab = {f: [] for f in Z}
    for f in Z:
        for i in range(nk):
            G = g3(Z[f], i)
            w, s = best_shared(G)
            sf = scores(G, Wfix)
            tab[f].append({"w": w, "s": s, "wfix": Wfix[sf.argmax()], "sfix": float(sf.max()), "G": G})
    for f, o in (("V1", "VM"), ("VM", "V1")):
        i = int(np.argmax([t["s"] for t in tab[o]]))                    # setting chosen on the other fold
        w = tab[o][i]["w"]
        G = tab[f][i]["G"]
        s = float(scores(G, w[None])[0])
        ifx = int(np.argmax([t["sfix"] for t in tab[o]]))
        wfx = tab[o][ifx]["wfix"]
        sfx = float(scores(tab[f][ifx]["G"], wfx[None])[0])
        Wv = best_pervar(tab[o][i]["G"])
        spv, rpv = score_pervar(G, Wv)
        j = int(np.argmax([t["s"] for t in tab[f]]))
        res["cand"][f] = {
            "setting_from_other": keys[i], "w_from_other[ridge,X]": w.round(2).tolist(), "score": s,
            "delta": s - res["ref"][f]["score"], "r": scores_pv(G, w[None])[0].round(4).tolist(),
            "fix0.20": {"setting": keys[ifx], "wX": float(round(wfx[1], 2)), "score": sfx,
                        "delta_vs_ref_w0.20": sfx - res["ref"][f]["score_w0.20"]},
            "pervar": {"w_from_other": Wv.round(2).tolist(), "score": spv, "delta": spv - res["ref"][f]["score"],
                       "r": rpv.round(4).tolist()},
            "oracle": {"setting": keys[j], "w": tab[f][j]["w"].round(2).tolist(), "score": tab[f][j]["s"],
                       "delta": tab[f][j]["s"] - res["ref"][f]["score"]}}
    d = [res["cand"][f]["delta"] for f in ("V1", "VM")]
    res["pass"] = min(d) >= BAR
    # robustness: settings ranked by the minimum over folds of the gain with weights fitted on the other fold
    rows = []
    for i in range(nk):
        g = {}
        for f, o in (("V1", "VM"), ("VM", "V1")):
            w = tab[o][i]["w"]
            g[f] = float(scores(tab[f][i]["G"], w[None])[0]) - res["ref"][f]["score"]
        rows.append((min(g.values()), keys[i], g["V1"], g["VM"], tab["V1"][i]["w"].tolist(), tab["VM"][i]["w"].tolist()))
    rows.sort(reverse=True)
    res["top_settings_by_min_xfit_gain(diag)"] = [
        {"setting": k, "V1": round(a, 5), "VM": round(b, 5), "w_V1fit": np.round(wa, 2).tolist(),
         "w_VMfit": np.round(wb, 2).tolist()} for _, k, a, b, wa, wb in rows[:15]]
    return res


def add_r(G0, col, w, beta):
    """r = RMSE/C per variable of (1-w) ens + w FBn3 + beta_v c (additive correction, day_analog.py)."""
    q = (1 - w) ** 2 * G0[:, 0, 0] + 2 * w * (1 - w) * G0[:, 0, 1] + w ** 2 * G0[:, 1, 1]
    x = (1 - w) * col[:, 0] + w * col[:, 1]
    return np.sqrt(np.maximum(q + 2 * beta * x + beta ** 2 * col[:, 2], 0)) / C


def fit_beta(G0, col, w, hi=1.5):
    x = (1 - w) * col[:, 0] + w * col[:, 1]
    return np.clip(-x / np.maximum(col[:, 2], 1e-12), 0, hi)


def run_additive(prefix, vm):
    Z = {"V1": load(prefix, "V1"), "VM": load(prefix, vm)}
    keys = Z["V1"]["keys"]
    assert keys == Z["VM"]["keys"]
    res = {"prefix": prefix, "vm_pool": vm, "ref": {}, "cand": {}}
    wref = {}
    for f, o in (("V1", "VM"), ("VM", "V1")):
        w, _ = best_shared(Z[o]["G0"], W1)
        wref[f] = float(w[0])
        res["ref"][f] = {"w_ridge_from_other": wref[f], "score": float(scores(Z[f]["G0"], w[None])[0]),
                         "score_w0.20": float(scores(Z[f]["G0"], np.array([[0.20]]))[0])}
    for f, o in (("V1", "VM"), ("VM", "V1")):
        out = {}
        for tag, w_f, w_o in (("xfit_w", wref[f], wref[o]), ("w0.20", 0.20, 0.20)):
            # the other fold's own ridge weight is the one fitted on THIS fold's partner (= wref[o]) -> beta there
            best = None
            for i, k in enumerate(keys):
                b = fit_beta(Z[o]["G0"], Z[o]["cols"][i], w_f)
                so = 1 - add_r(Z[o]["G0"], Z[o]["cols"][i], w_f, b).mean()
                if best is None or so > best[0]:
                    best = (so, i, b)
            _, i, b = best
            r = add_r(Z[f]["G0"], Z[f]["cols"][i], w_f, b)
            ref = res["ref"][f]["score"] if tag == "xfit_w" else res["ref"][f]["score_w0.20"]
            sf = float(1 - r.mean())
            oracle = max(1 - add_r(Z[f]["G0"], Z[f]["cols"][j], w_f,
                                   fit_beta(Z[f]["G0"], Z[f]["cols"][j], w_f)).mean() for j in range(len(keys)))
            out[tag] = {"w_ridge": w_f, "setting_from_other": keys[i], "beta_from_other": b.round(2).tolist(),
                        "score": sf, "delta": sf - ref, "r": r.round(4).tolist(), "oracle_delta": float(oracle - ref)}
        res["cand"][f] = out
    res["pass"] = min(res["cand"][f]["xfit_w"]["delta"] for f in ("V1", "VM")) >= BAR
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="grid_i")
    ap.add_argument("--vm", default="VM", help="VM file tag: VM (non-May pool) or VMfwd (Feb-Apr pool)")
    ap.add_argument("--json")
    ap.add_argument("--additive", action="store_true", help="day_analog.py correction (blend + beta c)")
    a = ap.parse_args()
    if a.additive:
        r = run_additive(a.prefix, a.vm)
        for f in ("V1", "VM"):
            print(f, "ref", round(r["ref"][f]["score"], 5), json.dumps(r["cand"][f]))
        print("PASS" if r["pass"] else "no pass")
        if a.json:
            assert not os.path.exists(a.json), a.json
            json.dump(r, open(a.json, "w"), indent=1, default=float)
        sys.exit(0)
    r = run(a.prefix, a.vm)
    for f in ("V1", "VM"):
        rf, c = r["ref"][f], r["cand"][f]
        print(f"{f}: ref C11b analog {rf['score']:.5f} (w {rf['w_ridge_from_other']}) | cand {c['score']:.5f} "
              f"({c['delta']:+.5f}) {c['setting_from_other']} w {c['w_from_other[ridge,X]']} r {c['r']}")
        print(f"    @ridge0.20: ref {rf['score_w0.20']:.5f} cand {c['fix0.20']['score']:.5f} "
              f"({c['fix0.20']['delta_vs_ref_w0.20']:+.5f}) {c['fix0.20']['setting']} wX {c['fix0.20']['wX']}")
        print(f"    per-var: {c['pervar']['score']:.5f} ({c['pervar']['delta']:+.5f}) w {c['pervar']['w_from_other']}")
        print(f"    oracle : {c['oracle']['score']:.5f} ({c['oracle']['delta']:+.5f}) {c['oracle']['setting']} w {c['oracle']['w']}")
    print("PASS" if r["pass"] else "no pass", "(bar +%.4f on both folds)" % BAR)
    for row in r["top_settings_by_min_xfit_gain(diag)"][:8]:
        print("  ", row)
    if a.json:
        assert not os.path.exists(a.json), a.json
        json.dump(r, open(a.json, "w"), indent=1, default=float)
