"""T23: does the ridge as an INPUT channel beat blending with the ridge?  V1 (June) and VM (May), official metric.

Members (2-seed equal means, validation predictions):
  R    : T23R_* (unet.py --extra-input = out-of-fold FBn3 fields), train/exp/out/t23
  B    : T23B_* (default unet.py, same session and config), train/exp/out/t23  -> matched baseline
  B14  : T14B_* (the T14 default twins, other Colab session), train/exp/out/t14  -> second reference
  FBn3 : T13's fold-trained ridge (train/exp/out/fam2/FBn3_{v1,vm}_val.npy)
Protocol (T21): 00 UTC wind fix (alpha 0.5, t8_eval.wind_map fitted on the fold's training hours) applied to every
member; blend = (1 - w) * net + w * FBn3 with one shared weight, fitted on the OTHER fold (grid 0.01) by maximizing
the official score of blend+fix (exact via the per-variable error Gram matrices, t21_eval.scores).
Bar: R+fix >= blend(B, FBn3)+fix + 0.003 on BOTH folds.

  python train/exp/t23/t23_eval.py --json train/exp/out/t23/t23_eval.json
"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "fam2"))
import numpy as np
from common import load, splits, score, gfs_to_wrf, VARS
from t8_eval import wind_map, apply_fix
from fam_eval import member, gram
from t21_eval import grid, scores

OUT = os.path.join(HERE, "..", "out")
BAR = 0.003
TAG = {"V1": "v1", "VM": "vm"}
NETS = {"R": "t23/T23R", "B": "t23/T23B", "B14": "t14/T14B"}


def net(prefix, fold):
    fs = [f"{OUT}/{prefix}_{TAG[fold]}_s{k}" for k in (0, 1)]
    seeds = [json.load(open(f + ".json"))["val_score"] for f in fs]
    P = sum(np.load(f + "_val.npy").astype(np.float32) for f in fs) / 2
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P, seeds


def sc(P, Yv, tv):
    s, r = score(P, Yv, tv)
    return {"score": float(s), "rmse": {k: float(v) for k, v in r.items()}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.json:
        assert not os.path.exists(a.json), f"{a.json} exists"
    d = load()
    Xg = gfs_to_wrf(d["Xtr"], d)
    t, Y = d["ttr"], d["Ytr"]
    Fx, Gm, res = {}, {}, {"alone": {}, "blend": {}}
    for fold in ("V1", "VM"):
        tr, va = splits(t)[fold]
        tv, Yv = t[va], Y[va]
        lin = wind_map(Xg, t, Y, tr, (0,))(Xg[va], tv)
        P, seeds = {}, {}
        for k, pre in NETS.items():
            P[k], seeds[k] = net(pre, fold)
        P["FBn3"] = member("FBn3", fold)[0]
        Fx[fold] = {k: apply_fix(v, tv, lin, 0.5) for k, v in P.items()}
        Gm[fold] = {k: gram([Fx[fold][k], Fx[fold]["FBn3"]], Yv, tv) for k in NETS}
        res["alone"][fold] = {k: {"seeds_plain": seeds.get(k), "plain": sc(P[k], Yv, tv), "fix": sc(Fx[fold][k], Yv, tv)}
                              for k in P}
        Fx[fold]["_Yv_tv"] = (Yv, tv)
        del P
    Wf = grid(1)
    for k in NETS:
        res["blend"][k] = {}
        for fold, other in (("V1", "VM"), ("VM", "V1")):
            w = float(Wf[scores(Gm[other][k], Wf).argmax()][0])
            w_in = float(Wf[scores(Gm[fold][k], Wf).argmax()][0])
            Yv, tv = Fx[fold]["_Yv_tv"]
            Pb = (1 - w) * Fx[fold][k] + w * Fx[fold]["FBn3"]
            Pb[..., 0] = np.clip(Pb[..., 0], 0, 100)
            res["blend"][k][fold] = {"w_fitted_on_other": w, "w_infold": w_in, **sc(Pb, Yv, tv)}
    # verdicts
    v = {}
    for fold in ("V1", "VM"):
        bb = res["blend"]["B"][fold]["score"]
        v[fold] = {"R+fix minus blend(B,FBn3)+fix": res["alone"][fold]["R"]["fix"]["score"] - bb,
                   "blend(R,FBn3)+fix minus blend(B,FBn3)+fix": res["blend"]["R"][fold]["score"] - bb,
                   "R plain minus B plain": res["alone"][fold]["R"]["plain"]["score"] - res["alone"][fold]["B"]["plain"]["score"],
                   "R+fix minus B+fix": res["alone"][fold]["R"]["fix"]["score"] - res["alone"][fold]["B"]["fix"]["score"],
                   "blend(B14,FBn3)+fix minus blend(B,FBn3)+fix": res["blend"]["B14"][fold]["score"] - bb}
    res["delta"] = v
    res["pass_input_beats_blend"] = all(v[f]["R+fix minus blend(B,FBn3)+fix"] >= BAR for f in v)
    res["pass_R_blended_beats_blend"] = all(v[f]["blend(R,FBn3)+fix minus blend(B,FBn3)+fix"] >= BAR for f in v)
    for fold in ("V1", "VM"):
        print(f"== {fold}")
        for k, r in res["alone"][fold].items():
            print(f"  {k:5s} seeds {r['seeds_plain']}  plain {r['plain']['score']:.5f} {r['plain']['rmse']}  "
                  f"+fix {r['fix']['score']:.5f} {r['fix']['rmse']}")
        for k in NETS:
            r = res["blend"][k][fold]
            print(f"  blend({k},FBn3)+fix w {r['w_fitted_on_other']:.2f} (in-fold {r['w_infold']:.2f}) "
                  f"{r['score']:.5f} {r['rmse']}")
        print("  " + json.dumps({k: round(x, 5) for k, x in v[fold].items()}))
    print("pass (R+fix vs blended baseline, bar +0.003 both folds):", res["pass_input_beats_blend"],
          "| pass (R blended vs blended baseline):", res["pass_R_blended_beats_blend"])
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1, default=float)
