"""T22d: build the C14 candidates (pattern of train/exp/t25/t25_build.py) from full-data test predictions.

  members (test, RH clipped per member): ens20 (t12_pca.C1_MODELS, split=full), FBn3_full (fam2), AnEnR_full (t22a),
           LGBr_full (t22b); 00 UTC model = out/t25/h00_full.npz (fitted on all training 00 UTC frames)
  00 UTC : final = alpha_v * h00 + (1 - alpha_v) * blend(w)     other hours : final = blend(w)     -> RH clip
  coefficients (8, 4, 5) on [ens, FBn3, AnEnR, LGBr, h00] from t22d_eval.py's coef npz, key '<name>|C13halpha'
  (pre-registered member weights, alpha = the C13h build alphas fitted on V1)
Checks before building: (1) the C11b recipe (0.8/0.2 blend + old 0.5 wind fix + clip) reproduces C11b.csv;
(2) the same code path with C13h's coefficients (t25_eval_v2_coef.npz 'C13h|fitV1') reproduces C13h.csv;
then per candidate: columns, 646800 rows, ids, no NaN.  Writes <name>.csv/.zip/.txt/.json; refuses to overwrite.

  python train/exp/t22d/t22d_build.py --coef-npz train/exp/out/t22d/t22d_eval_coef.npz --names C14a C14b C14c
"""
import argparse, hashlib, json, os, sys, time, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "fam2"),
                os.path.join(HERE, "..", "t25")]
import numpy as np
import pandas as pd
from common import load, gfs_to_wrf, hours, find, write_submission, VARS
from t8_eval import wind_map, apply_fix
from t12_pca import C1_MODELS
from fam_c11 import blend
import h00 as H
import fitter as F

D = os.path.join(HERE, "..", "out")
CANDS = os.path.join(D, "cands")
WEIGHTS = {"C14a": [0.70, 0.20, 0.0, 0.10], "C14b": [0.70, 0.0, 0.20, 0.10], "C14c": [0.65, 0.15, 0.10, 0.10]}
DESC = {"C14a": "0.70 ens20 + 0.20 FBn3_full + 0.10 LGBr_full", "C14b": "0.70 ens20 + 0.20 AnEnR_full + 0.10 LGBr_full",
        "C14c": "0.65 ens20 + 0.15 FBn3_full + 0.10 AnEnR_full + 0.10 LGBr_full"}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def clipped(p):
    P = np.load(p).astype(np.float32)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def assemble(Ps, Cf, H0, hte):
    """Final prediction (n, 70, 35, 4) on the scored hours from coefficients (8, 4, M + 1) on [Ps..., h00]."""
    M = len(Ps)
    alpha = Cf[0, :, M]
    Q = np.full_like(Ps[0], np.nan)
    for b, hh in enumerate(range(0, 24, 3)):
        m = hte == hh
        if b == 0:
            B0 = blend([P[m] for P in Ps], Cf[0, :, :M] / (1 - alpha)[:, None])
            Q[m] = alpha.astype(np.float32) * H0 + (1 - alpha).astype(np.float32) * B0
        else:
            Q[m] = blend([P[m] for P in Ps], Cf[b, :, :M])
    Q[..., 0] = np.clip(Q[..., 0], 0, 100)
    return Q


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--coef-npz", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--eval-json", default=os.path.join(D, "t22d", "t22d_eval.json"))
    a = ap.parse_args()
    for n in a.names:
        for ext in (".csv", ".zip", ".txt", ".json"):
            assert not os.path.exists(f"{CANDS}/{n}{ext}"), f"{n}{ext} exists; write a new name"
    t0 = time.time()
    ev = {o["name"]: o for o in json.load(open(a.eval_json))["rows"]}
    d = load()
    tte = d["tte"]
    hte = hours(tte)
    ens = None
    for n in C1_MODELS:
        assert json.load(open(f"{D}/{n}.json"))["args"]["split"] == "full", n
        x = np.load(f"{D}/{n}_test.npy").astype(np.float32)
        ens = x if ens is None else ens + x
    ens /= len(C1_MODELS)
    # (ens is not clipped before blending, exactly as fam_c11 / t25_build: the blend output is clipped)
    assert json.load(open(f"{D}/fam2/FBn3_full.json"))["args"]["split"] == "full"
    assert json.load(open(f"{D}/t22a/AnEnR_full.json"))["args"]["split"] == "full"
    assert json.load(open(f"{D}/t22b/LGBr_full.json"))["ctx"] == "full"
    Ps = [ens, clipped(f"{D}/fam2/FBn3_full_test.npy"), clipped(f"{D}/t22a/AnEnR_full_test.npy"),
          clipped(f"{D}/t22b/LGBr_full_test.npy")]
    for P in Ps:                                         # members 1..3 RH-clipped as fam_c11 build does
        assert P.shape == (len(tte), 70, 35, 4) and np.isfinite(P).all()
    Xg, Xte = gfs_to_wrf(d["Xtr"], d), gfs_to_wrf(d["Xte"], d)
    sample = pd.read_csv(find("sample_submission.csv"))
    pos = {k: i for i, k in enumerate(tte)}
    parts = sample["id"].str.split("_", expand=True)
    ti, rr, cc_ = parts[0].map(pos).values, parts[1].astype(int).values, parts[2].astype(int).values

    def cmp(P, csv):
        ref = pd.read_csv(csv)
        out = {}
        for k, v in enumerate(VARS):
            x = P[ti, rr, cc_, k].astype(np.float64)
            dr = np.abs(x.round(3) - ref[v].values)
            out[v] = {"max_abs_rounded": float(dr.max()), "n_cells_diff": int((dr > 1e-6).sum()),
                      "max_abs_unrounded": float(np.abs(x - ref[v].values).max())}
        return out

    # (1) C11b recipe (fam_c11 build: blend 0.8/0.2 -> old wind fix -> clip)
    lin = wind_map(Xg, d["ttr"], d["Ytr"], np.ones(len(d["ttr"]), bool), (0,))(Xte, tte)
    P11 = apply_fix(blend(Ps[:2], np.array([[0.8, 0.2]] * 4)), tte, lin, 0.5)
    P11[..., 0] = np.clip(P11[..., 0], 0, 100)
    rep = {"C11b": cmp(P11, f"{CANDS}/C11b.csv")}
    del P11, lin, Xg
    # (2) C13h through the same assemble() path
    mdl = H.load_h00(f"{D}/t25/h00_full.npz")
    j0 = hte == 0
    H0 = H.predict_h00(mdl, d["Xte"][j0], Xte[j0])
    C13 = np.load(f"{D}/t25/t25_eval_v2_coef.npz")["C13h|fitV1"]
    rep["C13h"] = cmp(assemble(Ps[:2], C13, H0, hte), f"{CANDS}/C13h.csv")
    print("reproduction:", json.dumps(rep), flush=True)
    for k, r in rep.items():
        assert max(x["max_abs_rounded"] for x in r.values()) < 0.0011, (k, r)
        assert max(x["max_abs_unrounded"] for x in r.values()) < 0.0006, (k, r)

    c13h = pd.read_csv(f"{CANDS}/C13h.csv")
    built = {}
    for name in a.names:
        Cf = np.load(a.coef_npz)[f"{name}|C13halpha"]
        assert Cf.shape == (8, 4, 5) and np.allclose(Cf.sum(-1), 1) and np.allclose(Cf[1:, :, 4], 0), name
        assert np.allclose(Cf[1:], Cf[1:2]) and np.allclose(Cf[1, 0, :4], WEIGHTS[name]), (name, Cf[1, 0])
        alpha = Cf[0, :, 4]
        assert np.allclose(alpha, C13[0, :, 2]), (name, alpha)
        Q = assemble(Ps, Cf, H0, hte)
        out = f"{CANDS}/{name}.csv"
        write_submission(Q, tte, out)
        cc = pd.read_csv(out)
        checks = {"columns": list(cc.columns) == list(sample.columns), "rows": len(cc) == len(sample) == 646800,
                  "ids": bool((cc["id"].values == sample["id"].values).all()), "no_nan": not cc.isna().any().any(),
                  "RH_in_0_100": bool(cc["RH"].between(0, 100).all())}
        assert all(checks.values()), (name, checks)
        is00 = cc["id"].str[8:10].values == "00"
        diff = {v: {"mean_abs_00UTC": round(float(np.abs(cc[v].values[is00] - c13h[v].values[is00]).mean()), 5),
                    "mean_abs_other": round(float(np.abs(cc[v].values[~is00] - c13h[v].values[~is00]).mean()), 5),
                    "max_abs": round(float(np.abs(cc[v].values - c13h[v].values).max()), 4)} for v in VARS}
        zp = f"{CANDS}/{name}.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            z.write(out, arcname=name + ".csv")
        s_csv, s_zip = sha(out), sha(zp)
        e = ev[name]["fixed"]
        val = (f"V1 {e['V1']['score']:.5f} ({e['V1']['gain_vs_C13h']:+.5f} vs C13h analog, "
               f"{e['V1']['gain_vs_REF']:+.5f} vs C11b analog) / VM {e['VM']['score']:.5f} "
               f"({e['VM']['gain_vs_C13h']:+.5f}, {e['VM']['gain_vs_REF']:+.5f})")
        desc = (f"{DESC[name]} (shared weights, pre-registered), then the T25 00 UTC model at 00 UTC with the C13h "
                f"alphas {np.round(alpha, 3).tolist()}, RH clip; validation {val}")
        open(f"{CANDS}/{name}.txt", "w").write(f"{name}: {desc} | csv sha256 {s_csv} | zip sha256 {s_zip}\n")
        json.dump({"desc": desc, "coef_npz": a.coef_npz, "coef_key": f"{name}|C13halpha",
                   "members": {"ens": C1_MODELS, "FBn3": "fam2/FBn3_full", "AnEnR": "t22a/AnEnR_full",
                               "LGBr": "t22b/LGBr_full", "h00": "t25/h00_full.npz"},
                   "weights_ens_FBn3_AnEnR_LGBr": WEIGHTS[name], "alpha00_RH_T_U_V": alpha.round(4).tolist(),
                   "coef": F.describe(Cf, 4), "reproduction": rep, "checks": checks, "abs_diff_vs_C13h": diff,
                   "validation_fixed_alpha": {f: {k: e[f][k] for k in ("score", "r_RH_T_U_V", "gain_vs_C13h",
                                                  "gain_vs_REF", "gain_vs_C13h_00UTC_only",
                                                  "gain_vs_C13h_other_hours_only", "boot_vs_C13h")}
                                              for f in ("V1", "VM")},
                   "sha256_csv": s_csv, "sha256_zip": s_zip,
                   "means_scored_hours": dict(zip(VARS, Q[hte % 3 == 0].mean((0, 1, 2)).round(3).tolist()))},
                  open(f"{CANDS}/{name}.json", "w"), indent=1, default=float)
        built[name] = {"zip": s_zip, "csv": s_csv, "checks": checks, "diff_vs_C13h": diff}
        print(name, zp, "zip", s_zip, "csv", s_csv, checks, "\n  |cand - C13h|:", diff, flush=True)
        del Q, cc
    print(f"done {(time.time() - t0) / 60:.1f} min")
