"""T38: build candidate C18 = stacker (fitted on the FULL context's out-of-fold rows) applied to ens20 + zoo8_full,
then 0.90 stack + 0.10 LGBr_full, the 00 UTC model with the C13h alphas, RH clip (pattern of t29_build.py).

  stacker  : stack.py on out/t38 full-context OOF U-Nets (T38_full_b*) + OOF zoo8 (zoo8oof_full_scored.npz);
             (sig, lam, intercept) chosen by the same inner 5-block CV as t38_eval.py, then one fit on all OOF rows
  test     : U = ens20 (t12_pca.C1_MODELS, split=full), Z = out/t29/zoo8_full_test.npy, G = gfs_to_wrf(Xte)
  final    : assemble([S, LGBr_full], coef 0.90 / 0.10 + C13h alphas, h00_full) -> RH clip
Checks before writing: the eval json passed; the same assemble() path reproduces C15c.csv; per candidate columns,
646800 rows, ids, no NaN, RH in [0, 100].  Writes C18.csv/.zip/.txt/.json under out/cands; refuses to overwrite.

  python train/exp/t38/t38_build.py --eval-json train/exp/out/t38/t38_eval.json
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
import stack as ST
from t38_eval import oof_data, select_and_fit, OUTD

CANDS = os.path.join(OUTD, "cands")
NAME = "C18"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-json", required=True)
    a = ap.parse_args()
    ev = json.load(open(a.eval_json))
    assert ev["pass"], "the T38 eval did not pass; C18 is not built"
    for ext in (".csv", ".zip", ".txt", ".json"):
        assert not os.path.exists(f"{CANDS}/{NAME}{ext}"), f"{NAME}{ext} exists"
    log = lambda s: print(s, flush=True)
    t0 = time.time()
    d = load()
    tte, ttr = d["tte"], d["ttr"]
    hte = hours(tte)
    ms = hte % 3 == 0
    gid = ST.group_ids(d)
    Gtr = gfs_to_wrf(d["Xtr"], d).reshape(len(ttr), -1, 4)
    o = oof_data("full", d, Gtr)
    coef, gpred, best, cv, base = select_and_fit(o, gid, log)
    del o, Gtr
    ens = None
    for n in C1_MODELS:
        assert json.load(open(f"{OUTD}/{n}.json"))["args"]["split"] == "full", n
        x = np.load(f"{OUTD}/{n}_test.npy").astype(np.float32)
        ens = x if ens is None else ens + x
    ens /= len(C1_MODELS)
    ens_c = ens.copy()
    ens_c[..., 0] = np.clip(ens_c[..., 0], 0, 100)
    zoo = clipped(f"{OUTD}/t29/zoo8_full_test.npy")
    lgb = clipped(f"{OUTD}/t22b/LGBr_full_test.npy")
    fb = clipped(f"{OUTD}/fam2/FBn3_full_test.npy")
    an = clipped(f"{OUTD}/t22a/AnEnR_full_test.npy")
    Xte = gfs_to_wrf(d["Xte"], d)
    P_ = 70 * 35
    sr = np.flatnonzero(ms)
    S = np.full_like(ens, np.nan)
    S[sr] = ST.predict(coef, ens_c[sr].reshape(-1, P_, 4), zoo[sr].reshape(-1, P_, 4), Xte[sr].reshape(-1, P_, 4),
                       ST.hour_index(tte[sr]), gpred, best["intercept"]).reshape(-1, 70, 35, 4)
    mdl = H.load_h00(f"{OUTD}/t25/h00_full.npz")
    j0 = hte == 0
    H0 = H.predict_h00(mdl, d["Xte"][j0], Xte[j0])
    A13 = np.load(f"{OUTD}/t25/t25_eval_v2_coef.npz")["C13h|fitV1"][0, :, 2]
    # reproduction of C15c through the same assemble() path
    sample = pd.read_csv(find("sample_submission.csv"))
    pos = {k: i for i, k in enumerate(tte)}
    parts = sample["id"].str.split("_", expand=True)
    ti, rr, cc_ = parts[0].map(pos).values, parts[1].astype(int).values, parts[2].astype(int).values
    C15 = np.load(f"{OUTD}/t29/t29_eval_coef.npz")["C15c|C13halpha"]
    C15 = np.concatenate([C15[..., :5], C15[..., 6:]], -1)
    Q15 = assemble([ens, fb, zoo, an, lgb], C15, H0, hte)
    ref = pd.read_csv(f"{CANDS}/C15c.csv")
    rep = {v: float(np.abs(Q15[ti, rr, cc_, k].round(3) - ref[v].values).max()) for k, v in enumerate(VARS)}
    log(f"C15c reproduction max |diff| (rounded): {rep}")
    assert max(rep.values()) < 0.0011, rep
    del Q15, fb, an
    Gz = np.zeros((8, 4, 3, 3))
    Cf, _ = F.fit_coef(Gz, 1.0, 2, True, "shared", alpha=tuple(A13), w_fixed=[0.9, 0.1])
    Q = assemble([S, lgb], Cf, H0, hte)
    out = f"{CANDS}/{NAME}.csv"
    write_submission(Q, tte, out)
    cc = pd.read_csv(out)
    checks = {"columns": list(cc.columns) == list(sample.columns), "rows": len(cc) == len(sample) == 646800,
              "ids": bool((cc["id"].values == sample["id"].values).all()), "no_nan": not cc.isna().any().any(),
              "RH_in_0_100": bool(cc["RH"].between(0, 100).all())}
    assert all(checks.values()), checks
    diff = {v: {"mean_abs": round(float(np.abs(cc[v].values - ref[v].values).mean()), 5),
                "max_abs": round(float(np.abs(cc[v].values - ref[v].values).max()), 4)} for v in VARS}
    zp = f"{CANDS}/{NAME}.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.write(out, arcname=NAME + ".csv")
    s_csv, s_zip = sha(out), sha(zp)
    e = {r["name"]: r for r in ev["rows"]}["ST_ens_L"]
    val = " / ".join(f"{f} {e[f]['score']:.5f} ({e[f]['gain_vs_refB_C15c']:+.5f} vs the C15c analog, "
                     f"p5 {e[f]['boot_vs_refB_C15c']['p5']:+.5f})" for f in ("V1", "VM"))
    desc = (f"0.90 stack + 0.10 LGBr_full, stack = hour-local ridge stacker (T38; groups {best['groups']}, features "
            f"{best['feat']}, sig {best['sig']}, lam "
            f"{best['lam']}, intercept {best['intercept']}) on [ens20, zoo8_full, GFS] anchored at 0.60 / 0.40, fitted on "
            f"the full context's out-of-fold U-Net + zoo8; then the T25 00 UTC model with the C13h alphas "
            f"{np.round(A13, 3).tolist()}, RH clip; validation {val}")
    open(f"{CANDS}/{NAME}.txt", "w").write(f"{NAME}: {desc} | csv sha256 {s_csv} | zip sha256 {s_zip}\n")
    json.dump({"desc": desc, "stacker_best": best, "inner_cv_full": cv, "inner_cv_base_full": base,
               "members": {"ens": C1_MODELS, "zoo8": "t29/zoo8_full_test.npy", "LGBr": "t22b/LGBr_full",
                           "h00": "t25/h00_full.npz", "oof": "out/t38/T38_full_b*_oof.npz + zoo8oof_full_scored.npz"},
               "alpha00_RH_T_U_V": A13.round(4).tolist(), "c15c_reproduction": rep, "checks": checks,
               "abs_diff_vs_C15c": diff, "sha256_csv": s_csv, "sha256_zip": s_zip,
               "means_scored_hours": dict(zip(VARS, Q[ms].mean((0, 1, 2)).round(3).tolist()))},
              open(f"{CANDS}/{NAME}.json", "w"), indent=1, default=float)
    np.savez(f"{OUTD}/t38/stack_full_coef.npz", **{k: v for k, v in coef.items() if k in ("mu", "sd", "beta", "rbar", "groups")})
    log(f"{NAME} zip {s_zip} csv {s_csv} {checks}\n  |C18 - C15c|: {diff}\ndone {(time.time() - t0) / 60:.1f} min")
