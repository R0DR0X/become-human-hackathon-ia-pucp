"""T13: C11 = per-variable blend of the U-Net ensemble with family members, then the 00 UTC wind fix (alpha 0.5,
t8_eval.wind_map fitted on training hours) and the T12 PCA projection (t12_pca.Proj, raw space, pixel centre, k=75,
fitted on training WRF fields).

  check : the validation analog on V1 and VM (fold-trained members, fix and PCA fitted on the fold's training hours),
          reported against the plain ensemble and against the C10 analog (ensemble + fix + PCA)
  build : full-data test predictions -> CSV with the t8_build.py checks; refuses to overwrite.

  python train/exp/fam2/fam_c11.py check --members FA2 FBn3 --weights '[[...], ...]'      (4 rows x (1 + M))
  python train/exp/fam2/fam_c11.py build --members FA2 FBn3 --weights '...' --out train/exp/out/cands/C11.csv
  --pca 0 skips the PCA projection (C11a/C11b: blend + 00 UTC fix only).  build also checks that the ens20 + fix
  part reproduces the submitted C1.csv (3-decimal rounding), as t12_pca.py does.
Weight rows are [w_ens, w_member1, ...] per variable (RH, T, U, V) and must sum to 1.
"""
import argparse, glob, hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
import pandas as pd
from common import load, splits, score, gfs_to_wrf, find, write_submission, VARS
from t8_eval import BASE, wind_map, apply_fix, mean_of
from t12_pca import Proj, C1_MODELS
from fam_eval import member, OUT

D = os.path.join(HERE, "..", "out")


def blend(Ps, W):
    P = sum(Ps[i] * W[:, i].astype(np.float32) for i in range(len(Ps)))
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def check(a, W):
    d = load()
    Xg = gfs_to_wrf(d["Xtr"], d)
    t, Y = d["ttr"], d["Ytr"]
    res = {}
    for fold in ("V1", "VM"):
        tr, va = splits(t)[fold]
        tv, Yv, Xv = t[va], Y[va], Xg[va]
        ens = mean_of(BASE[fold])
        Ps = [ens] + [member(m, fold)[0] for m in a.members]
        lin = wind_map(Xg, t, Y, tr, (0,))(Xv, tv)
        s = lambda P: score(P, Yv, tv)[0]
        B = blend(Ps, W)
        Bf = apply_fix(B, tv, lin, 0.5)
        Ef = apply_fix(ens, tv, lin, 0.5)
        if not a.pca:
            r = {"ens": s(ens), "C1_analog(ens+fix)": s(Ef), "blend": s(B), "blend+fix": s(Bf)}
            r["minus_C1_analog"] = r["blend+fix"] - r["C1_analog(ens+fix)"]
            r["minus_ens"] = r["blend+fix"] - r["ens"]
            res[fold] = r
            print(fold, json.dumps({k: round(v, 5) for k, v in r.items()}), flush=True)
            continue
        pr = Proj(Y[tr], Xg[tr], t[tr], "raw", "pixel")
        r = {"ens": s(ens), "blend": s(B), "blend+fix": s(Bf), "blend+fix+pca75": s(pr.apply(Bf, Xv, tv, 75, range(4))),
             "C10_analog(ens+fix+pca75)": s(pr.apply(Ef, Xv, tv, 75, range(4)))}
        r["pca_gain_on_blend"] = r["blend+fix+pca75"] - r["blend+fix"]
        r["C11_minus_C10_analog"] = r["blend+fix+pca75"] - r["C10_analog(ens+fix+pca75)"]
        r["C11_minus_ens"] = r["blend+fix+pca75"] - r["ens"]
        res[fold] = r
        print(fold, json.dumps({k: round(v, 5) for k, v in r.items()}), flush=True)
        del pr
    return res


def build(a, W):
    for p in (a.out, a.out.replace(".csv", ".json")):
        assert not os.path.exists(p), f"{p} exists; write a new name"
    d = load()
    ens = None
    for n in C1_MODELS:
        assert json.load(open(f"{D}/{n}.json"))["args"]["split"] == "full", n
        x = np.load(f"{D}/{n}_test.npy").astype(np.float32)
        ens = x if ens is None else ens + x
    ens /= len(C1_MODELS)
    Ps, used = [ens], {"ens": C1_MODELS}
    for m in a.members:
        fs = sorted(glob.glob(f"{OUT}/{m}_full_s*_test.npy")) or [f"{OUT}/{m}_full_test.npy"]
        for f in fs:
            assert json.load(open(f.replace("_test.npy", ".json")))["args"]["split"] == "full", f
        x = sum(np.load(f).astype(np.float32) for f in fs) / len(fs)
        x[..., 0] = np.clip(x[..., 0], 0, 100)
        Ps.append(x); used[m] = [os.path.basename(f)[:-9] for f in fs]
    Xg, Xte = gfs_to_wrf(d["Xtr"], d), gfs_to_wrf(d["Xte"], d)
    fit = np.ones(len(d["ttr"]), bool)
    lin = wind_map(Xg, d["ttr"], d["Ytr"], fit, (0,))(Xte, d["tte"])
    sample = pd.read_csv(find("sample_submission.csv"))
    pos = {k: i for i, k in enumerate(d["tte"])}
    parts = sample["id"].str.split("_", expand=True)
    ti, rr, cc_ = parts[0].map(pos).values, parts[1].astype(int).values, parts[2].astype(int).values
    E1 = apply_fix(ens, d["tte"], lin, 0.5)                             # C1 = ens20 + fix, as t8_build.py
    E1[..., 0] = np.clip(E1[..., 0], 0, 100)
    c1 = pd.read_csv(f"{D}/cands/C1.csv")
    c1_err = {v: float(np.abs(E1[ti, rr, cc_, k].round(3) - c1[v].values).max()) for k, v in enumerate(VARS)}
    print("C1 reproduction max |diff| vs C1.csv:", c1_err, flush=True)
    assert max(c1_err.values()) < 0.0011, c1_err
    P = apply_fix(blend(Ps, W), d["tte"], lin, 0.5)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    if a.pca:
        pr = Proj(d["Ytr"], Xg, d["ttr"], "raw", "pixel")              # PCA on ALL training WRF fields
        Q = pr.apply(P, Xte, d["tte"], a.pca, range(4))
    else:
        Q = P
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    write_submission(Q, d["tte"], a.out)
    s, cc = pd.read_csv(find("sample_submission.csv")), pd.read_csv(a.out)
    checks = {"columns": list(cc.columns) == list(s.columns), "rows": len(cc) == len(s) == 646800,
              "ids": bool((cc["id"].values == s["id"].values).all()), "no_nan": not cc.isna().any().any()}
    diff = {v: {"max": round(float(np.abs(cc[v].values - c1[v].values).max()), 4),
                "mean": round(float(np.abs(cc[v].values - c1[v].values).mean()), 4)} for v in VARS}
    sha = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
    recipe = "per-variable blend -> 00 UTC wind fix alpha 0.5 (all training 00 UTC hours)"
    recipe += f" -> PCA raw/pixel k={a.pca} (all training hours)" if a.pca else " (no PCA)"
    json.dump({"recipe": recipe, "c1_reproduction_maxdiff": c1_err,
               "members": used, "weights_rows_RH_T_U_V": W.tolist(), "validation_analog": a.analog,
               "checks": checks, "sha256": sha, "abs_diff_vs_C1": diff,
               "means": dict(zip(VARS, Q.mean((0, 1, 2)).round(3).tolist()))},
              open(a.out.replace(".csv", ".json"), "w"), indent=1)
    print(a.out, checks, sha, "\n|cand-C1|:", diff)
    assert all(checks.values())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["check", "build"])
    p.add_argument("--members", nargs="+", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--json")
    p.add_argument("--pca", type=int, default=75, help="k of the T12 PCA projection (0 = off)")
    p.add_argument("--analog", help="JSON string of the validation analog recorded in the sidecar")
    p.add_argument("--out")
    a = p.parse_args()
    W = np.array(json.loads(a.weights), dtype=np.float64)
    assert W.shape == (4, 1 + len(a.members)) and np.allclose(W.sum(1), 1), W
    if a.mode == "check":
        r = check(a, W)
        if a.json:
            assert not os.path.exists(a.json), f"{a.json} exists"
            json.dump({"members": a.members, "weights": W.tolist(), "folds": r}, open(a.json, "w"), indent=1)
    else:
        build(a, W)
