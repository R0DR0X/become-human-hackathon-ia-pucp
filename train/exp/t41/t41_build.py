"""T41: build the C17 candidates (pattern of train/exp/t29/t29_build.py) from full-data test predictions.

  members (test, RH clipped per member): ens20 (t12_pca.C1_MODELS, split=full, not clipped before blending),
           zoo8_full (out/t29/zoo8_full_test.npy), zoo5_full (out/t41/zoo5_full_scored.npy, t41/zoo5_full.py),
           LGBr_full (out/t22b/LGBr_full_test.npy); 00 UTC model = out/t25/h00_full.npz
  00 UTC : final = alpha_v * h00 + (1 - alpha_v) * W_v . P     other hours : final = W_v . P     -> RH clip
  coefficients (8, 4, 5) on [ens, zoo8, zoo5, LGBr, h00] from t41_eval.py's coef npz, key '<name>|C13halpha'
  (pre-registered per-variable weights, the C13h alphas); only combinations that pass the T41 bar are built.
Check before building: the same assemble() path with the C15c analog coefficients reproduces C15c.csv within rounding;
then per candidate: columns, 646800 rows, ids, no NaN, RH in [0, 100].  Writes <name>.csv/.zip/.txt/.json under
out/cands; refuses to overwrite.

  .venv/bin/python train/exp/t41/t41_build.py --coef-npz train/exp/out/t41/t41_eval_coef.npz --names C17b [C17a]
"""
import argparse, json, os, sys, time, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "fam2"),
                os.path.join(HERE, "..", "t25"), os.path.join(HERE, "..", "t22d")]
import numpy as np
import pandas as pd
from common import load, gfs_to_wrf, hours, find, write_submission, VARS
from t12_pca import C1_MODELS
from t22d_build import assemble, clipped, sha
import h00 as H
import fitter as F

D = os.path.normpath(os.path.join(HERE, "..", "out"))
CANDS = os.path.join(D, "cands")
NAMES = ["ens", "zoo8", "zoo5", "LGBr"]
DESC = {"C17b": "per-variable weights on [ens20, zoo5_full, LGBr_full] RH 0.55/0.45/0, T 0.40/0.45/0.15, "
                "U 0.55/0.30/0.15, V 0.55/0.35/0.10 (zoo5 = mean of HLc5, HLd_tau30, HLg_lag6, GLtau30, HLf_lag0)",
        "C17a": "per-variable weights on [ens20, zoo8_full, LGBr_full] RH 0.55/0.45/0, T 0.40/0.45/0.15, "
                "U 0.55/0.30/0.15, V 0.55/0.35/0.10"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--coef-npz", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--eval-json", default=os.path.join(D, "t41", "t41_eval.json"))
    a = ap.parse_args()
    ev = {o["name"]: o for o in json.load(open(a.eval_json))["rows"]}
    for n in a.names:
        assert n in DESC and ev[n]["pass"], f"{n} does not pass the T41 bar; not built"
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
    assert json.load(open(f"{D}/t22b/LGBr_full.json"))["ctx"] == "full"
    zrep = json.load(open(f"{D}/t41/zoo5_full.json"))
    assert zrep["n_fit"] == len(d["ttr"]) and zrep["n_scored"] == int(ms.sum()), zrep
    z5 = np.full(ens.shape, np.nan, np.float32)
    z5[ms] = np.load(f"{D}/t41/zoo5_full_scored.npy")
    z5[..., 0] = np.clip(z5[..., 0], 0, 100)
    Ps = [ens, clipped(f"{D}/t29/zoo8_full_test.npy"), z5, clipped(f"{D}/t22b/LGBr_full_test.npy")]
    for P in Ps:
        assert P.shape == (len(tte), 70, 35, 4) and np.isfinite(P[ms]).all()
    Xte = gfs_to_wrf(d["Xte"], d)
    mdl = H.load_h00(f"{D}/t25/h00_full.npz")
    H0 = H.predict_h00(mdl, d["Xte"][hte == 0], Xte[hte == 0])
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

    CF = np.load(a.coef_npz)
    rep = {"C15c": cmp(assemble(Ps, CF["C15c_analog|C13halpha"], H0, hte), f"{CANDS}/C15c.csv")}
    print("reproduction:", json.dumps(rep), flush=True)
    for k, r in rep.items():
        assert max(x["max_abs_rounded"] for x in r.values()) < 0.0011, (k, r)
        assert max(x["max_abs_unrounded"] for x in r.values()) < 0.0006, (k, r)

    ref15 = pd.read_csv(f"{CANDS}/C15c.csv")
    is00 = ref15["id"].str[8:10].values == "00"
    for name in a.names:
        Cf = CF[f"{name}|C13halpha"]
        assert Cf.shape == (8, 4, 5) and np.allclose(Cf.sum(-1), 1) and np.allclose(Cf[1:, :, 4], 0), name
        assert np.allclose(Cf[1:], Cf[1:2]), name
        W = Cf[1, :, :4]
        alpha = Cf[0, :, 4]
        Q = assemble(Ps, Cf, H0, hte)
        out = f"{CANDS}/{name}.csv"
        write_submission(Q, tte, out)
        cc = pd.read_csv(out)
        checks = {"columns": list(cc.columns) == list(sample.columns), "rows": len(cc) == len(sample) == 646800,
                  "ids": bool((cc["id"].values == sample["id"].values).all()), "no_nan": not cc.isna().any().any(),
                  "RH_in_0_100": bool(cc["RH"].between(0, 100).all())}
        assert all(checks.values()), (name, checks)
        diff = {v: {"mean_abs_00UTC": round(float(np.abs(cc[v].values[is00] - ref15[v].values[is00]).mean()), 5),
                    "mean_abs_other": round(float(np.abs(cc[v].values[~is00] - ref15[v].values[~is00]).mean()), 5),
                    "max_abs": round(float(np.abs(cc[v].values - ref15[v].values).max()), 4)} for v in VARS}
        zp = f"{CANDS}/{name}.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            z.write(out, arcname=name + ".csv")
        s_csv, s_zip = sha(out), sha(zp)
        e = ev[name]
        val = " / ".join(f"{f} {e[f]['score']:.5f} ({e[f]['gain_vs_C15c']:+.5f} vs C15c analog, boot p5 "
                         f"{e[f]['boot_vs_C15c']['p5']:+.5f})" for f in ("V1", "VM"))
        desc = (f"{DESC[name]} (pre-registered, T39 lever 1), then the T25 00 UTC model at 00 UTC with the C13h "
                f"alphas {np.round(alpha, 3).tolist()}, RH clip; validation {val}")
        open(f"{CANDS}/{name}.txt", "w").write(f"{name}: {desc} | csv sha256 {s_csv} | zip sha256 {s_zip}\n")
        json.dump({"desc": desc, "coef_npz": a.coef_npz, "coef_key": f"{name}|C13halpha",
                   "members": {"ens": C1_MODELS, "zoo8": "t29/zoo8_full_test.npy (zoo.py)",
                               "zoo5": "t41/zoo5_full_scored.npy (t41/zoo5_full.py, zoo.fit_zoo)",
                               "LGBr": "t22b/LGBr_full", "h00": "t25/h00_full.npz"},
                   "W_var_x_" + "_".join(NAMES): W.round(4).tolist(), "alpha00_RH_T_U_V": alpha.round(4).tolist(),
                   "coef": F.describe(Cf, 4), "reproduction": rep, "checks": checks, "abs_diff_vs_C15c": diff,
                   "validation_fixed_alpha": {f: {k: e[f][k] for k in ("score", "r_RH_T_U_V", "gain_vs_C15c",
                                                  "dr_vs_C15c", "boot_vs_C15c", "blocks_vs_C15c")}
                                              for f in ("V1", "VM")},
                   "sha256_csv": s_csv, "sha256_zip": s_zip,
                   "means_scored_hours": dict(zip(VARS, Q[ms].mean((0, 1, 2)).round(3).tolist()))},
                  open(f"{CANDS}/{name}.json", "w"), indent=1, default=float)
        print(name, zp, "zip", s_zip, "csv", s_csv, checks, "\n  |cand - C15c|:", diff, flush=True)
        del Q, cc
    print(f"done {(time.time() - t0) / 60:.1f} min")
