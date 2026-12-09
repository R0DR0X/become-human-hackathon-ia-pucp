"""T12: smooth the ensemble by projecting its outputs onto the top-k principal components of the TRAINING WRF
fields (per variable, 2450-pixel vectors).  PCA is fitted on each fold's training hours only (never on
validation labels, never on the leaderboard).

Variants:
  space  raw   : PCA of the WRF field Y itself
         resid : PCA of Y - (GFS_interp + bias(hour, pixel)), bias fitted on the same training hours
  center pixel : subtract the global per-pixel training mean
         hour  : subtract the per-(hour-of-day, pixel) training mean
Projection: P_k = c + (P - c) V_k V_k^T   (c = the same center, in the same space), then RH clipped to [0, 100].

  python train/exp/t12_pca.py eval [--json out/t12/eval.json]
  python train/exp/t12_pca.py build --space raw --center pixel --k 100 --vars RH T U V \
      --gains '{...}' --out train/exp/out/cands/C10.csv
"""
import argparse, hashlib, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import pandas as pd
from common import load, splits, score, hours, gfs_to_wrf, find, write_submission, C, VARS
from t8_eval import BASE, wind_map, apply_fix, mean_of

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
KS = (25, 50, 75, 100, 150, 200)
C1_MODELS = ["F64_s0", "F64_s1", "F64_s2", "F64_s3", "F64_s4", "B_lag5_bias_full", "F64lr_s0", "F64lr_s1",
             "F48_e7_s0", "F48_d2_s0", "F48_s0", "F48_s1", "FTH_s0", "FTH_s1", "FHD_s0", "FDO_s0", "FNL_s0",
             "FALL_s0", "FSW2_s0", "FM_s0"]


class Proj:
    """Per-variable PCA fitted on training fields; projects new fields onto the top-k components."""

    def __init__(self, Y, Xg, t, space, center):
        self.space, self.center = space, center
        h = hours(t)
        self.bias = None
        if space == "resid":
            self.bias = np.stack([(Y[h == k] - Xg[h == k]).mean(0) for k in range(24)])      # (24,70,35,4)
        F = self._to_space(Y, Xg, h)
        if center == "pixel":
            self.mu = F.mean(0, dtype=np.float64).astype(np.float32)[None]                    # (1,70,35,4)
        else:
            self.mu = np.stack([F[h == k].mean(0, dtype=np.float64) for k in range(24)]).astype(np.float32)
        A = F - self._mu(h)
        n = A.shape[0]
        self.V = []                                                                            # per var (2450,2450)
        for v in range(4):
            a = A[..., v].reshape(n, -1).astype(np.float64)
            w, U = np.linalg.eigh(a.T @ a)
            self.V.append(U[:, ::-1].astype(np.float32))                                        # descending
        self.evr = [None] * 4

    def _mu(self, h):
        return self.mu if self.center == "pixel" else self.mu[h]

    def _to_space(self, P, Xg, h):
        return P if self.space == "raw" else P - Xg - self.bias[h]

    def apply(self, P, Xg, t, k, vars_):
        """Return a copy of P with each variable in vars_ projected onto its top-k components."""
        h = hours(t)
        F = self._to_space(P, Xg, h)
        mu = np.broadcast_to(self._mu(h), F.shape)
        out = P.copy()
        n = P.shape[0]
        for v in vars_:
            Vk = self.V[v][:, :k]
            a = (F[..., v] - mu[..., v]).reshape(n, -1)
            proj = (a @ Vk) @ Vk.T + mu[..., v].reshape(n, -1)
            if self.space == "resid":
                proj = proj + (Xg[..., v] + self.bias[h][..., v]).reshape(n, -1)
            out[..., v] = proj.reshape(P.shape[:3])
        out[..., 0] = np.clip(out[..., 0], 0, 100)
        return out


def per_var_gain(P0, P1, Y, t):
    """Score gain per variable (additive: total gain = sum over variables)."""
    m = hours(t) % 3 == 0
    r0 = np.sqrt(((P0[m].astype(np.float64) - Y[m]) ** 2).mean((0, 1, 2))) / C
    r1 = np.sqrt(((P1[m].astype(np.float64) - Y[m]) ** 2).mean((0, 1, 2))) / C
    return (r0 - r1) / 4


def evaluate(a):
    d = load()
    Xg = gfs_to_wrf(d["Xtr"], d)
    t, Y = d["ttr"], d["Ytr"]
    res = {}
    for fold in ("V1", "VM"):
        tr, va = splits(t)[fold]
        tv, Yv, Xv = t[va], Y[va], Xg[va]
        plain = mean_of(BASE[fold])
        lin = wind_map(Xg, t, Y, tr, (0,))(Xv, tv)
        fixed = apply_fix(plain, tv, lin, 0.5)
        res[fold] = {"plain_score": score(plain, Yv, tv)[0], "fix_score": score(fixed, Yv, tv)[0]}
        print(f"== {fold}: plain {res[fold]['plain_score']:.5f}  +fix {res[fold]['fix_score']:.5f}", flush=True)
        for space in ("raw", "resid"):
            for center in ("pixel", "hour"):
                pr = Proj(Y[tr], Xg[tr], t[tr], space, center)
                for base_name, B in (("plain", plain), ("fix", fixed)):
                    for k in KS:
                        g = per_var_gain(B, pr.apply(B, Xv, tv, k, range(4)), Yv, tv)
                        res[fold][f"{space}|{center}|{base_name}|{k}"] = g.tolist()
                print(f"   {space}/{center} done", flush=True)
                del pr
    # summary tables and the selection rule
    rows = []
    for space in ("raw", "resid"):
        for center in ("pixel", "hour"):
            for base_name in ("plain", "fix"):
                for k in KS:
                    key = f"{space}|{center}|{base_name}|{k}"
                    g1, gm = np.array(res["V1"][key]), np.array(res["VM"][key])
                    sel = [v for v in range(4) if g1[v] > 0 and gm[v] > 0]
                    rows.append(dict(key=key, mode="all", vars=list(range(4)), V1=g1.sum(), VM=gm.sum(),
                                     pv1=g1.round(5).tolist(), pvm=gm.round(5).tolist()))
                    rows.append(dict(key=key, mode="sel", vars=sel, V1=g1[sel].sum(), VM=gm[sel].sum(),
                                     pv1=g1.round(5).tolist(), pvm=gm.round(5).tolist()))
    print("\nkey (space|center|base|k)        mode  V1 gain  VM gain  min    per-var V1 [RH,T,U,V] | VM")
    for r in rows:
        print(f"{r['key']:32s} {r['mode']:4s} {r['V1']:+.5f} {r['VM']:+.5f} {min(r['V1'], r['VM']):+.5f} "
              f"{r['pv1']} | {r['pvm']} vars={[VARS[v] for v in r['vars']]}")
    cand = [r for r in rows if r["key"].split("|")[2] == "fix" and r["vars"]]
    best = max(cand, key=lambda r: min(r["V1"], r["VM"]))
    print("\nCHOSEN (on the +fix base, rule: max of min(V1, VM) gain):", best["key"], best["mode"],
          [VARS[v] for v in best["vars"]], f"V1 {best['V1']:+.5f} VM {best['VM']:+.5f}")
    if min(best["V1"], best["VM"]) <= 0:
        print("NO SETTING GAINS ON BOTH FOLDS")
    if a.json:
        assert not os.path.exists(a.json), f"{a.json} exists"
        os.makedirs(os.path.dirname(a.json), exist_ok=True)
        json.dump({"folds": res, "rows": rows, "chosen": best}, open(a.json, "w"), indent=1, default=float)


def build(a):
    assert not os.path.exists(a.out), f"{a.out} exists; write a new name"
    side = a.out.replace(".csv", ".json")
    assert not os.path.exists(side), f"{side} exists"
    for n in C1_MODELS:
        split = json.load(open(f"{D}/{n}.json"))["args"]["split"]
        assert split == "full", f"{n} was trained with split={split}"
    P = None
    for n in C1_MODELS:                                       # exactly t8_build.py: mean, 00 UTC fix 0.5, clip
        x = np.load(f"{D}/{n}_test.npy").astype(np.float32)
        P = x if P is None else P + x
    P /= len(C1_MODELS)
    d = load()
    Xg, Xte = gfs_to_wrf(d["Xtr"], d), gfs_to_wrf(d["Xte"], d)
    fit = np.ones(len(d["ttr"]), bool)
    lin = wind_map(Xg, d["ttr"], d["Ytr"], fit, (0,))(Xte, d["tte"])
    P = apply_fix(P, d["tte"], lin, 0.5)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    # C1 reproduction check against the submitted C1.csv (3-decimal rounding)
    c1 = pd.read_csv(f"{D}/cands/C1.csv")
    sample = pd.read_csv(find("sample_submission.csv"))
    pos = {k: i for i, k in enumerate(d["tte"])}
    parts = sample["id"].str.split("_", expand=True)
    ti, r, c = parts[0].map(pos).values, parts[1].astype(int).values, parts[2].astype(int).values
    c1_err = {v: float(np.abs(P[ti, r, c, k].round(3) - c1[v].values).max()) for k, v in enumerate(VARS)}
    print("C1 reproduction max |diff| vs C1.csv:", c1_err, flush=True)
    assert max(c1_err.values()) < 0.0011, c1_err
    vars_ = [VARS.index(v) for v in a.vars]
    pr = Proj(d["Ytr"], Xg, d["ttr"], a.space, a.center)                # PCA on ALL training WRF fields
    Q = pr.apply(P, Xte, d["tte"], a.k, vars_)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    write_submission(Q, d["tte"], a.out)
    s = pd.read_csv(find("sample_submission.csv"))
    cc = pd.read_csv(a.out)
    checks = {
        "columns": list(cc.columns) == list(s.columns),
        "rows": len(cc) == len(s) == 646800,
        "ids": bool((cc["id"].values == s["id"].values).all()),
        "no_nan": not cc.isna().any().any(),
    }
    diff = {v: {"max": round(float(np.abs(cc[v].values - c1[v].values).max()), 4),
                "mean": round(float(np.abs(cc[v].values - c1[v].values).mean()), 4)} for v in VARS}
    sha = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
    json.dump({"base": "C1 (ens20 equal mean + 00 UTC wind fix alpha 0.5, as t8_build.py)", "models": C1_MODELS,
               "windfix_alpha": 0.5, "pca": {"k": a.k, "space": a.space, "center": a.center, "vars": a.vars,
                                             "fit": "all training WRF hours"},
               "fold_gains": json.loads(a.gains) if a.gains else None, "c1_reproduction_maxdiff": c1_err,
               "abs_diff_vs_C1": diff, "checks": checks, "sha256": sha,
               "means": dict(zip(VARS, Q.mean((0, 1, 2)).round(3).tolist()))}, open(side, "w"), indent=1)
    print(a.out, checks, sha, "\n|C10-C1|:", diff)
    assert all(checks.values())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["eval", "build"])
    p.add_argument("--json")
    p.add_argument("--space", choices=["raw", "resid"], default="raw")
    p.add_argument("--center", choices=["pixel", "hour"], default="pixel")
    p.add_argument("--k", type=int, default=100)
    p.add_argument("--vars", nargs="+", default=VARS)
    p.add_argument("--gains", help="JSON string of the fold gains recorded in the sidecar")
    p.add_argument("--out")
    a = p.parse_args()
    evaluate(a) if a.mode == "eval" else build(a)
