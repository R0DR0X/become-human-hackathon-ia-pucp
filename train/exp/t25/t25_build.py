"""T25 step 5: full-data candidates = the C11b blend (built as fam_c11.py build) with the 00 UTC model (h00.py) in
place of the 00 UTC wind fix, RH clipped as C11b does.

  * blend members: ens20 (t12_pca.C1_MODELS, split=full) and FBn3_full (fam2), combined with fam_c11.blend
  * the 00 UTC model is fitted on ALL training 00 UTC frames and applied to the test 00 UTC frames:
        00 UTC : final = alpha_v * h00 + (1 - alpha_v) * blend(w_0v)       other hours : final = blend(w_hv)
  * coefficients C (8, 4, 3) on [ens, FBn3, h00] come from t25_eval.py (--coef-npz, --coef-key, e.g. 'C13h|fitV1'
    = ridge weight 0.20 with alphas fitted on V1 / June, the C11b rule)
  * checks: the C11b recipe (same blend + old wind fix) reproduces C11b.csv; ids / rows / NaN; for a shared-weight
    key every non-00 UTC value equals C11b.csv exactly
  * writes <out>.csv, <out>.zip (the CSV deflated), <out>.txt (one-line description + sha256), <out>.json and the
    fitted 00 UTC model <h00-npz> (for the notebook, T26); refuses to overwrite.

  python train/exp/t25/t25_build.py --coef-npz train/exp/out/t25/t25_eval_v2_coef.npz --coef-key 'C13h|fitV1' \
      --out train/exp/out/cands/C13h.csv --h00-npz train/exp/out/t25/h00_full.npz --desc '...'
"""
import argparse, hashlib, json, os, sys, time, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "fam2")]
import numpy as np
import pandas as pd
from common import load, gfs_to_wrf, hours, find, write_submission, VARS
from t8_eval import wind_map, apply_fix
from t12_pca import C1_MODELS
from fam_c11 import blend
from fam_eval import OUT
import h00 as H
import fitter as F

D = os.path.join(HERE, "..", "out")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--coef-npz", required=True)
    ap.add_argument("--coef-key", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--h00-npz", help="save the fitted full-data 00 UTC model here (skipped if it already exists "
                                      "and matches)")
    ap.add_argument("--desc", required=True)
    a = ap.parse_args()
    base = a.out[:-4]
    for p in (a.out, base + ".zip", base + ".txt", base + ".json"):
        assert not os.path.exists(p), f"{p} exists; write a new name"
    t0 = time.time()
    Cf = np.load(a.coef_npz)[a.coef_key]
    assert Cf.shape == (8, 4, 3) and np.allclose(Cf.sum(-1), 1) and np.allclose(Cf[1:, :, 2], 0), Cf
    alpha = Cf[0, :, 2]
    d = load()
    tte = d["tte"]
    ens = None
    for n in C1_MODELS:
        assert json.load(open(f"{D}/{n}.json"))["args"]["split"] == "full", n
        x = np.load(f"{D}/{n}_test.npy").astype(np.float32)
        ens = x if ens is None else ens + x
    ens /= len(C1_MODELS)
    fpath = f"{OUT}/FBn3_full_test.npy"
    assert json.load(open(fpath.replace("_test.npy", ".json")))["args"]["split"] == "full"
    fb = np.load(fpath).astype(np.float32)
    fb[..., 0] = np.clip(fb[..., 0], 0, 100)
    Ps = [ens, fb]
    Xg, Xte = gfs_to_wrf(d["Xtr"], d), gfs_to_wrf(d["Xte"], d)
    htr, hte = hours(d["ttr"]), hours(tte)

    # C11b recipe reproduction (fam_c11 build: blend 0.8/0.2 -> old wind fix -> clip)
    lin = wind_map(Xg, d["ttr"], d["Ytr"], np.ones(len(d["ttr"]), bool), (0,))(Xte, tte)
    W11 = np.array([[0.8, 0.2]] * 4)
    P11 = apply_fix(blend(Ps, W11), tte, lin, 0.5)
    P11[..., 0] = np.clip(P11[..., 0], 0, 100)
    sample = pd.read_csv(find("sample_submission.csv"))
    pos = {k: i for i, k in enumerate(tte)}
    parts = sample["id"].str.split("_", expand=True)
    ti, rr, cc_ = parts[0].map(pos).values, parts[1].astype(int).values, parts[2].astype(int).values
    c11b = pd.read_csv(f"{D}/cands/C11b.csv")
    rep = {v: float(np.abs(P11[ti, rr, cc_, k].round(3) - c11b[v].values).max()) for k, v in enumerate(VARS)}
    print("C11b reproduction max |diff| vs C11b.csv:", rep, flush=True)
    assert max(rep.values()) < 0.0011, rep
    del P11, lin

    # 00 UTC model on all training 00 UTC frames
    mdl = H.fit_h00(d, Xg, htr == 0, lam=0.01, rh_phys=False)
    if a.h00_npz and not os.path.exists(a.h00_npz):
        H.save_h00(mdl, a.h00_npz)
    elif a.h00_npz:
        old = H.load_h00(a.h00_npz)
        assert all(np.allclose(old[f"W{v}"], mdl[f"W{v}"]) for v in range(4)), "h00 npz differs"
    j0 = hte == 0
    H0 = H.predict_h00(mdl, d["Xte"][j0], Xte[j0])
    del Xg

    # candidate
    Q = np.full_like(ens, np.nan)                                     # the CSV holds the scored hours only
    for b, hh in enumerate(range(0, 24, 3)):
        m = hte == hh
        if b == 0:
            w0 = Cf[0, :, :2] / (1 - alpha)[:, None]
            B0 = blend([P[m] for P in Ps], w0)
            Q[m] = alpha.astype(np.float32) * H0 + (1 - alpha).astype(np.float32) * B0
        else:
            Q[m] = blend([P[m] for P in Ps], Cf[b, :, :2])
    Q[..., 0] = np.clip(Q[..., 0], 0, 100)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    write_submission(Q, tte, a.out)
    cc = pd.read_csv(a.out)
    checks = {"columns": list(cc.columns) == list(sample.columns), "rows": len(cc) == len(sample) == 646800,
              "ids": bool((cc["id"].values == sample["id"].values).all()), "no_nan": not cc.isna().any().any()}
    is00 = cc["id"].str[8:10].values == "00"
    diff = {v: {"mean_abs_00UTC": round(float(np.abs(cc[v].values[is00] - c11b[v].values[is00]).mean()), 5),
                "mean_abs_other": round(float(np.abs(cc[v].values[~is00] - c11b[v].values[~is00]).mean()), 5),
                "max_abs_other": round(float(np.abs(cc[v].values[~is00] - c11b[v].values[~is00]).max()), 5)}
            for v in VARS}
    shared = np.allclose(Cf[1:], Cf[1:2]) and np.allclose(Cf[1:, :, :2], [0.8, 0.2])
    if shared:
        checks["other_hours_identical_to_C11b"] = all(diff[v]["max_abs_other"] == 0 for v in VARS)
    print(checks, "\n|cand - C11b|:", diff, flush=True)
    assert all(checks.values()), checks
    name = os.path.basename(base)
    zp = base + ".zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.write(a.out, arcname=name + ".csv")
    s_csv, s_zip = sha(a.out), sha(zp)
    open(base + ".txt", "w").write(f"{name}: {a.desc} | csv sha256 {s_csv} | zip sha256 {s_zip}\n")
    json.dump({"desc": a.desc, "coef_npz": a.coef_npz, "coef_key": a.coef_key, "coef": F.describe(Cf, 2),
               "alpha00_RH_T_U_V": alpha.round(4).tolist(), "h00": {"lam": 0.01, "rh_phys": False,
               "n_fit_00UTC_frames": int(mdl["n_fit"]), "npz": a.h00_npz},
               "members": {"ens": C1_MODELS, "FBn3": ["FBn3_full"]}, "c11b_reproduction_maxdiff": rep,
               "checks": checks, "abs_diff_vs_C11b": diff, "sha256_csv": s_csv, "sha256_zip": s_zip,
               "means_scored_hours": dict(zip(VARS, Q[hte % 3 == 0].mean((0, 1, 2)).round(3).tolist())), "minutes": (time.time() - t0) / 60},
              open(base + ".json", "w"), indent=1, default=float)
    print(zp, s_zip, "csv", s_csv, f"{(time.time() - t0) / 60:.1f} min")
