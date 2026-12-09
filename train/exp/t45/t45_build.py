"""T45: build a C20<x> candidate (pattern of train/exp/t41/t41_build.py) from full-data test predictions.

  members (test, RH clipped per member): ens20 (t12_pca.C1_MODELS, split=full), zoo8_full (out/t29), zoo5_full
           (out/t41/zoo5_full_scored.npy), LGBr_full (out/t22b), CB_full / PFN_full = zoo5_full + the residual of the
           full-context kernel (out/t45/{CB,PFN}_full.npz, scored test hours); 00 UTC model = out/t25/h00_full.npz
  coefficients (8, 4, 7) on [ens, zoo8, zoo5, LGBr, CB, PFN, h00] from t45_eval.py's coef npz, key '<row>|C13halpha'
  (pre-registered weights, the C13h alphas); only rows that pass the T45 bar are built.
Check before building: the same assemble() path with the C17b analog coefficients reproduces C17b.csv within rounding;
then per candidate: columns, 646800 rows, ids, no NaN, RH in [0, 100].  Writes <name>.csv/.zip/.txt/.json under
out/cands; refuses to overwrite.

  .venv/bin/python train/exp/t45/t45_build.py --row CB20 --name C20a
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
NAMES = ["ens", "zoo8", "zoo5", "LGBr", "CB", "PFN"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", required=True, help="t45_eval row name, e.g. CB20")
    ap.add_argument("--name", required=True, help="candidate name, C20<x>")
    ap.add_argument("--eval-json", default=os.path.join(D, "t45", "t45_eval.json"))
    a = ap.parse_args()
    assert a.name.startswith("C20")
    ev = {o["name"]: o for o in json.load(open(a.eval_json))["rows"]}
    assert ev[a.row].get("pass"), f"{a.row} does not pass the T45 bar; not built"
    for ext in (".csv", ".zip", ".txt", ".json"):
        assert not os.path.exists(f"{CANDS}/{a.name}{ext}"), f"{a.name}{ext} exists; write a new name"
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
    z5 = np.full(ens.shape, np.nan, np.float32)
    z5[ms] = np.load(f"{D}/t41/zoo5_full_scored.npy")
    z5[..., 0] = np.clip(z5[..., 0], 0, 100)
    pos = {k: i for i, k in enumerate(tte)}
    extra = {}
    for n in ("CB", "PFN"):
        p = f"{D}/t45/{n}_full.npz"
        M = z5.copy()
        if os.path.exists(p):
            z = np.load(p)
            ii = np.array([pos[k] for k in z["t"].astype(str)])
            M[ii] += z["R"].astype(np.float32)
            M[..., 0] = np.clip(M[..., 0], 0, 100)
            extra[n] = {"file": p, "rows": int(len(ii)), "json": json.load(open(p.replace(".npz", ".json")))["args"]}
        extra.setdefault(n, "missing: member = zoo5_full (weight must be 0)")
        extra[n + "_member"] = M
    Ps = [ens, clipped(f"{D}/t29/zoo8_full_test.npy"), z5, clipped(f"{D}/t22b/LGBr_full_test.npy"),
          extra.pop("CB_member"), extra.pop("PFN_member")]
    for P in Ps:
        assert P.shape == (len(tte), 70, 35, 4) and np.isfinite(P[ms]).all()
    Xte = gfs_to_wrf(d["Xte"], d)
    mdl = H.load_h00(f"{D}/t25/h00_full.npz")
    H0 = H.predict_h00(mdl, d["Xte"][hte == 0], Xte[hte == 0])
    sample = pd.read_csv(find("sample_submission.csv"))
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

    CF = np.load(a.eval_json.replace(".json", "_coef.npz"))
    rep = {"C17b": cmp(assemble(Ps, CF["C17b_analog|C13halpha"], H0, hte), f"{CANDS}/C17b.csv")}
    print("reproduction:", json.dumps(rep), flush=True)
    assert max(x["max_abs_rounded"] for x in rep["C17b"].values()) < 0.0011, rep
    assert max(x["max_abs_unrounded"] for x in rep["C17b"].values()) < 0.0006, rep
    Cf = CF[f"{a.row}|C13halpha"]
    assert Cf.shape == (8, 4, 7) and np.allclose(Cf.sum(-1), 1) and np.allclose(Cf[1:, :, 6], 0)
    W, alpha = Cf[1, :, :6], Cf[0, :, 6]
    for k, n in enumerate(NAMES):
        if W[:, k].any() and isinstance(extra.get(n), str):
            raise SystemExit(f"{n} has weight but no full-data residual")
    Q = assemble(Ps, Cf, H0, hte)
    out = f"{CANDS}/{a.name}.csv"
    write_submission(Q, tte, out)
    cc = pd.read_csv(out)
    checks = {"columns": list(cc.columns) == list(sample.columns), "rows": len(cc) == len(sample) == 646800,
              "ids": bool((cc["id"].values == sample["id"].values).all()), "no_nan": not cc.isna().any().any(),
              "RH_in_0_100": bool(cc["RH"].between(0, 100).all())}
    assert all(checks.values()), checks
    ref = pd.read_csv(f"{CANDS}/C17b.csv")
    diff = {v: round(float(np.abs(cc[v].values - ref[v].values).mean()), 5) for v in VARS}
    zp = f"{CANDS}/{a.name}.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.write(out, arcname=a.name + ".csv")
    s_csv, s_zip = sha(out), sha(zp)
    e = ev[a.row]
    val = " / ".join(f"{f} {e[f]['score']:.5f} ({e[f]['gain_vs_C17b']:+.5f} vs C17b analog, boot p5 "
                     f"{e[f]['boot_vs_C17b']['p5']:+.5f})" for f in ("V1", "VM"))
    desc = (f"C17b + T45 member(s) {e['adds']} (pre-registered weights {np.round(W, 3).tolist()} on {NAMES}), "
            f"00 UTC model with the C13h alphas, RH clip; validation {val}")
    open(f"{CANDS}/{a.name}.txt", "w").write(f"{a.name}: {desc} | csv sha256 {s_csv} | zip sha256 {s_zip}\n")
    json.dump({"desc": desc, "row": a.row, "members": {"ens": C1_MODELS, "extra": extra}, "coef": F.describe(Cf, 6),
               "reproduction": rep, "checks": checks, "mean_abs_diff_vs_C17b": diff, "validation": e,
               "sha256_csv": s_csv, "sha256_zip": s_zip}, open(f"{CANDS}/{a.name}.json", "w"), indent=1, default=float)
    print(a.name, zp, "zip", s_zip, "csv", s_csv, checks, "|cand - C17b| mean", diff, flush=True)
    print(f"done {(time.time() - t0) / 60:.1f} min")
