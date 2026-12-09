"""T29: build the C15 candidates (pattern of train/exp/t22d/t22d_build.py and train/exp/t25/t25_build.py).

  members (test, RH clipped per member): ens20 (t12_pca.C1_MODELS, split=full, not clipped before blending),
           FBn3_full (fam2), zoo8_full (out/t29/zoo8_full_test.npy, zoo.py --fold full), AnEnR_full (t22a),
           LGBr_full (t22b); 00 UTC model = out/t25/h00_full.npz (fitted on all training 00 UTC frames)
  00 UTC : final = alpha_v * h00 + (1 - alpha_v) * blend(w)     other hours : final = blend(w)     -> RH clip
  coefficients (8, 4, 7) on [ens, FBn3, zoo8, AnEnR, LGBr, zoo8_t28, h00] from t29_eval.py's coef npz, key
  '<name>|C13halpha' (pre-registered weights, the C13h alphas); only combinations that pass the T29 bar are built.
Checks before building: the same assemble() path reproduces C11b.csv (0.8/0.2 blend + old 0.5 wind fix), C13h.csv
and C14b.csv; then per candidate: columns, 646800 rows, ids, no NaN, RH in [0, 100].  Writes <name>.csv/.zip/.txt/.json
under out/cands; refuses to overwrite.

  python train/exp/t29/t29_build.py --coef-npz train/exp/out/t29/t29_eval_coef.npz --names C15a C15b C15c C15d
"""
import argparse, hashlib, json, os, sys, time, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "fam2"),
                os.path.join(HERE, "..", "t25"), os.path.join(HERE, "..", "t22d")]
import numpy as np
import pandas as pd
from common import load, gfs_to_wrf, hours, find, write_submission, VARS
from t8_eval import wind_map, apply_fix
from t12_pca import C1_MODELS
from fam_c11 import blend
from t22d_build import assemble, clipped, sha
import h00 as H
import fitter as F

D = os.path.normpath(os.path.join(HERE, "..", "out"))
CANDS = os.path.join(D, "cands")
NAMES = ["ens", "FBn3", "zoo8", "AnEnR", "LGBr"]
DESC = {"C15a": "0.60 ens20 + 0.40 zoo8_full", "C15b": "0.70 ens20 + 0.30 zoo8_full",
        "C15c": "0.55 ens20 + 0.35 zoo8_full + 0.10 LGBr_full",
        "C15d": "0.50 ens20 + 0.30 zoo8_full + 0.10 AnEnR_full + 0.10 LGBr_full"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--coef-npz", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--eval-json", default=os.path.join(D, "t29", "t29_eval.json"))
    a = ap.parse_args()
    ev = {o["name"]: o for o in json.load(open(a.eval_json))["rows"]}
    for n in a.names:
        assert n in DESC and ev[n]["pass"], f"{n} does not pass the T29 bar; not built"
        for ext in (".csv", ".zip", ".txt", ".json"):
            assert not os.path.exists(f"{CANDS}/{n}{ext}"), f"{n}{ext} exists; write a new name"
    t0 = time.time()
    d = load()
    tte = d["tte"]
    hte = hours(tte)
    ms = hte % 3 == 0
    ens = None
    for n in C1_MODELS:
        assert json.load(open(f"{D}/{n}.json"))["args"]["split"] == "full", n
        x = np.load(f"{D}/{n}_test.npy").astype(np.float32)
        ens = x if ens is None else ens + x
    ens /= len(C1_MODELS)
    assert json.load(open(f"{D}/fam2/FBn3_full.json"))["args"]["split"] == "full"
    assert json.load(open(f"{D}/t22a/AnEnR_full.json"))["args"]["split"] == "full"
    assert json.load(open(f"{D}/t22b/LGBr_full.json"))["ctx"] == "full"
    zrep = json.load(open(f"{D}/t29/zoo_full.json"))
    assert zrep["fold"] == "full" and zrep["n_fit"] == len(d["ttr"]), zrep
    Ps = [ens, clipped(f"{D}/fam2/FBn3_full_test.npy"), clipped(f"{D}/t29/zoo8_full_test.npy"),
          clipped(f"{D}/t22a/AnEnR_full_test.npy"), clipped(f"{D}/t22b/LGBr_full_test.npy")]
    for P in Ps:
        assert P.shape == (len(tte), 70, 35, 4) and np.isfinite(P[ms]).all()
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
    # (2) C13h and C14b through the same assemble() path
    mdl = H.load_h00(f"{D}/t25/h00_full.npz")
    j0 = hte == 0
    H0 = H.predict_h00(mdl, d["Xte"][j0], Xte[j0])
    C13 = np.load(f"{D}/t25/t25_eval_v2_coef.npz")["C13h|fitV1"]
    rep["C13h"] = cmp(assemble(Ps[:2], C13, H0, hte), f"{CANDS}/C13h.csv")
    C14 = np.load(f"{D}/t22d/t22d_eval_coef.npz")["C14b|C13halpha"]               # on [ens, FBn3, AnEnR, LGBr, h00]
    rep["C14b"] = cmp(assemble([Ps[0], Ps[1], Ps[3], Ps[4]], C14, H0, hte), f"{CANDS}/C14b.csv")
    print("reproduction:", json.dumps(rep), flush=True)
    for k, r in rep.items():
        assert max(x["max_abs_rounded"] for x in r.values()) < 0.0011, (k, r)
        assert max(x["max_abs_unrounded"] for x in r.values()) < 0.0006, (k, r)

    refs = {k: pd.read_csv(f"{CANDS}/{k}.csv") for k in ("C13h", "C14b")}
    built = {}
    for name in a.names:
        Cf = np.load(a.coef_npz)[f"{name}|C13halpha"]
        assert Cf.shape == (8, 4, 7) and np.allclose(Cf.sum(-1), 1) and np.allclose(Cf[1:, :, 6], 0), name
        assert np.allclose(Cf[:, :, 5], 0), "zoo8_t28 is a diagnostic member only"
        assert np.allclose(Cf[1:], Cf[1:2]) and np.allclose(Cf[0, :, 6], C13[0, :, 2]), name
        Cb = np.concatenate([Cf[..., :5], Cf[..., 6:]], -1)                          # [ens, FBn3, zoo8, AnEnR, LGBr, h00]
        alpha = Cb[0, :, 5]
        w = Cb[1, 0, :5].round(4).tolist()
        Q = assemble(Ps, Cb, H0, hte)
        out = f"{CANDS}/{name}.csv"
        write_submission(Q, tte, out)
        cc = pd.read_csv(out)
        checks = {"columns": list(cc.columns) == list(sample.columns), "rows": len(cc) == len(sample) == 646800,
                  "ids": bool((cc["id"].values == sample["id"].values).all()), "no_nan": not cc.isna().any().any(),
                  "RH_in_0_100": bool(cc["RH"].between(0, 100).all())}
        assert all(checks.values()), (name, checks)
        is00 = cc["id"].str[8:10].values == "00"
        diff = {k: {v: {"mean_abs_00UTC": round(float(np.abs(cc[v].values[is00] - R[v].values[is00]).mean()), 5),
                        "mean_abs_other": round(float(np.abs(cc[v].values[~is00] - R[v].values[~is00]).mean()), 5),
                        "max_abs": round(float(np.abs(cc[v].values - R[v].values).max()), 4)} for v in VARS}
                for k, R in refs.items()}
        zp = f"{CANDS}/{name}.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            z.write(out, arcname=name + ".csv")
        s_csv, s_zip = sha(out), sha(zp)
        e = ev[name]
        val = (f"V1 {e['V1']['score']:.5f} ({e['V1']['gain_vs_C13h']:+.5f} vs C13h analog, "
               f"{e['V1']['gain_vs_C14b']:+.5f} vs C14b analog) / VM {e['VM']['score']:.5f} "
               f"({e['VM']['gain_vs_C13h']:+.5f}, {e['VM']['gain_vs_C14b']:+.5f})")
        desc = (f"{DESC[name]} (shared weights, pre-registered), then the T25 00 UTC model at 00 UTC with the C13h "
                f"alphas {np.round(alpha, 3).tolist()}, RH clip; validation {val}")
        open(f"{CANDS}/{name}.txt", "w").write(f"{name}: {desc} | csv sha256 {s_csv} | zip sha256 {s_zip}\n")
        json.dump({"desc": desc, "coef_npz": a.coef_npz, "coef_key": f"{name}|C13halpha",
                   "members": {"ens": C1_MODELS, "FBn3": "fam2/FBn3_full", "zoo8": "t29/zoo8_full_test.npy (zoo.py)",
                               "AnEnR": "t22a/AnEnR_full", "LGBr": "t22b/LGBr_full", "h00": "t25/h00_full.npz"},
                   "weights_" + "_".join(NAMES): w, "alpha00_RH_T_U_V": alpha.round(4).tolist(),
                   "coef": F.describe(Cb, 5), "reproduction": rep, "checks": checks, "abs_diff_vs": diff,
                   "validation_fixed_alpha": {f: {k: e[f][k] for k in ("score", "r_RH_T_U_V", "gain_vs_C13h",
                                                  "gain_vs_C14b", "gain_vs_C13h_00UTC_only",
                                                  "gain_vs_C13h_other_hours_only", "boot_vs_C13h", "boot_vs_C14b")}
                                              for f in ("V1", "VM")},
                   "sha256_csv": s_csv, "sha256_zip": s_zip,
                   "means_scored_hours": dict(zip(VARS, Q[ms].mean((0, 1, 2)).round(3).tolist()))},
                  open(f"{CANDS}/{name}.json", "w"), indent=1, default=float)
        built[name] = {"zip": s_zip, "csv": s_csv, "checks": checks}
        print(name, zp, "zip", s_zip, "csv", s_csv, checks, "\n  |cand - ref|:", diff, flush=True)
        del Q, cc
    print(f"done {(time.time() - t0) / 60:.1f} min")
