"""T65 build (private Kaggle CPU kernel bh-t65-build; odd/tasks/model-iteration.md T65, S32; PREREG.md).
Never submits (the parent submits).  Inputs: the private kernel output bh-t62-build (C19.zip, t62_members.npz with the
scored-row members SLOT, ZOO5, ZOOA1, LGBR, AR, H0, tte, coef, d_test) and the official competition data.

Checks:
  1. C19 rebuilt from t62_members.npz (train/exp/t63/t63_build.rebuild_c19) == C19.csv in C19.zip (csv sha256).
  2. T58 rollout R recomputed on the test period here (t58_lib.ar_member, initial state = stored H0) vs stored AR;
     C19 rebuilt with the recomputed R vs C19.zip (max |diff|).
  3. C19m rebuilt here (C19 + lam D, T63 emit) == T63's C19m csv (sha256).
Candidates:
  C20r   = C19 with R replaced by R2 (rollout v2, t65_lib.ar2_member "hl_tau30", bag over lam x k), same coefficients
           (noU rollout weights RH/T 0.15, U 0, V 0.10) and the same U/V distance gate.
  C20r+m = C20r + lam_RH D_RH + lam_V D_V (lam of C19m: RH -0.2534, V +0.1102), D_v = test-period mean of
           ZOOA1 - SLOT per scored hour x pixel (C19 members), on the C20r csv values, rounded to 3 decimals, RH clipped.
Outputs: <out>/C20r.zip, C20r_m.zip (arcnames C20r.csv, C20r_m.csv), t65_build.json, t65_build.txt.

  python train/exp/t65/t65_build.py --out /kaggle/working/out
"""
import argparse, glob, hashlib, json, os, sys, time, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "t63"), os.path.join(HERE, "..", "t58"), os.path.join(HERE, "..", "t29"),
                os.path.join(HERE, "..", "t25"), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "..", "nb")]
import t63_build as T63                 # rebuild_c19, C19_ZIP_SHA, C19_CSV_SHA

C19M_CSV_SHA = "509989b3e17080e0ac4547bc16afde2f7b260e0411b2f690e7024893bcca6315"     # bh-t63-combo v2
LAM_M = {"RH": -0.2534, "T": 0.0, "U": 0.0, "V": 0.1102}                              # C19m (L110)
TEST_H00 = object()                                                                   # sentinel: stored H0


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def one(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    return hits[0] if hits else None


class HShim:
    """train/exp/t25/h00 with predict_h00(TEST_H00, ...) returning the stored C19 00 UTC prediction H0."""

    def __init__(self, H, H0):
        self.H, self.H0 = H, H0

    def fit_h00(self, *a, **k):
        return self.H.fit_h00(*a, **k)

    def predict_h00(self, m, X, Xg):
        if m is TEST_H00:
            assert len(X) == len(self.H0), (len(X), len(self.H0))
            return self.H0
        return self.H.predict_h00(m, X, Xg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    OUT = os.path.abspath(a.out)
    os.makedirs(OUT, exist_ok=True)
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    import pandas as pd
    from common import VARS, hours, find, write_submission
    import bh_repro as Rn
    import t54_lib as A
    import t58_lib as R58
    import t65_lib as T
    import zoo
    import h00 as H
    rep = {"lam_m": LAM_M, "prereg": "train/exp/t65/PREREG.md", "k_set": T.K_SET, "lam_set": T.LAM_SET,
           "sig": T.SIG, "tau": T.TAU}
    dump = lambda: json.dump(rep, open(f"{OUT}/t65_build.json", "w"), indent=1, default=float)

    # ---- inputs
    zp, mp = one("C19.zip"), one("t62_members.npz")
    assert zp and sha256(zp) == T63.C19_ZIP_SHA, f"C19.zip missing or wrong: {zp}"
    assert mp, "t62_members.npz missing"
    rep["inputs"] = {"C19_zip": zp, "C19_zip_sha256": sha256(zp), "members": mp, "members_sha256": sha256(mp)}
    M = dict(np.load(mp))
    sample = pd.read_csv(find("sample_submission.csv"))
    with zipfile.ZipFile(zp) as z:
        assert z.namelist() == ["C19.csv"], z.namelist()
        with z.open("C19.csv") as fh:
            c19 = pd.read_csv(fh)
    log("inputs ok", {k: v.shape for k, v in M.items()})

    def checks(c):
        num = c[VARS].to_numpy()
        return {"columns": list(c.columns) == list(sample.columns), "rows": len(c) == len(sample),
                "ids": bool(len(c) == len(sample) and (c["id"].values == sample["id"].values).all()),
                "finite": bool(np.isfinite(num).all()), "no_nan": not c.isna().any().any(),
                "RH_in_0_100": bool(c["RH"].between(0, 100).all()), "n_rows": int(len(c))}

    def diff(x, y):
        return {v: {"max_abs": float(np.abs(x[v].values - y[v].values).max()),
                    "mean_abs": float(np.abs(x[v].values - y[v].values).mean())} for v in VARS}

    def write_members(Mx, name):
        """C19 assembly (rebuild_c19) on the members Mx -> csv path, DataFrame."""
        P, ts = T63.rebuild_c19(Mx, Rn, hours)
        f = f"{OUT}/{name}.csv"
        write_submission(P, ts, f)
        return f, pd.read_csv(f)

    # ---- 1. C19 rebuild from the stored members
    f, rb = write_members(M, "C19_rebuilt")
    rep["check1_C19_rebuild"] = {"csv_sha256": sha256(f), "equals_zip_csv": sha256(f) == T63.C19_CSV_SHA,
                                 "vs_zip": diff(rb, c19)}
    os.remove(f)
    del rb
    log("check1:", json.dumps(rep["check1_C19_rebuild"]))
    assert rep["check1_C19_rebuild"]["equals_zip_csv"]
    dump()

    # ---- 2. T58 rollout R recomputed on the test period (initial state = stored H0)
    ctx = zoo.Context()
    tte = M["tte"]
    assert (ctx.t[ctx.ntr:] == tte).all()
    sc = hours(tte) % 3 == 0
    ts = tte[sc]
    H0 = np.asarray(M["H0"], np.float32)
    assert H0.shape == (int((hours(tte) == 0).sum()), 70, 35, 4), H0.shape
    li = ctx.lag_rows(A.AR_LAGS)
    tr = time.time()
    Xg = ctx.G[:ctx.ntr].reshape(ctx.ntr, 70, 35, 4)
    B, out, info = R58.ar_member(ctx, ctx.d, Xg, "full", TEST_H00, li, HShim(H, H0))
    del Xg
    Par, nfill = R58.ar_fields(B, out, ts, M["ZOO5"])
    Par[..., 0] = np.clip(Par[..., 0], 0, 100)
    info.pop("inner_days", None)
    info["scored_rows_filled_with_zoo5"] = nfill
    info["seconds"] = round(time.time() - tr, 1)
    f, rb = write_members({**M, "AR": Par}, "C19_recomputedR")
    rep["check2_R_recomputed"] = {"R_info": info, "max_abs_vs_stored_AR": np.abs(Par - M["AR"]).max((0, 1, 2)).tolist(),
                                  "C19_with_recomputed_R_vs_zip": diff(rb, c19),
                                  "C19_with_recomputed_R_csv_identical": sha256(f) == T63.C19_CSV_SHA}
    os.remove(f)
    del rb, B, out
    log("check2:", json.dumps({k: v for k, v in rep["check2_R_recomputed"].items() if k != "R_info"}),
        "lam", info["lam"])
    dump()

    # ---- R2 on the test period
    tr = time.time()
    r0 = np.flatnonzero(hours(tte) == 0)
    z0f = dict(zip(A.day_of(tte[r0]), H0.reshape(-1, 2450, 4)))
    R2, _, inf2 = T.ar2_member(ctx, "full", z0f, li, ts, M["ZOO5"], weighting="hl_tau30")
    inf2["seconds"] = round(time.time() - tr, 1)
    rep["R2"] = inf2
    rep["R2_vs_R"] = {"mean_abs": np.abs(R2 - Par).mean((0, 1, 2)).tolist(),
                      "mean_abs_vs_C19_members_SLOT": np.abs(R2 - M["SLOT"]).mean((0, 1, 2)).tolist()}
    del ctx, Par
    log("R2:", inf2["seconds"], "s, filled", inf2["scored_rows_filled"], json.dumps(rep["R2_vs_R"]))
    dump()

    # ---- C20r
    f, c20 = write_members({**M, "AR": R2}, "C20r")
    zips = {}

    def finish(name, f, c, desc, ref):
        ck = checks(c)
        r = {"checks": ck, "sanity_pass": all(v for k, v in ck.items() if k != "n_rows"), "sha256_csv": sha256(f),
             "means": {v: float(c[v].mean()) for v in VARS}, "vs_C19": diff(c, c19)}
        if ref is not None:
            r["vs_" + ref[0]] = diff(c, ref[1])
        if r["sanity_pass"]:
            zp_ = f"{OUT}/{name}.zip"
            with zipfile.ZipFile(zp_, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
                z.write(f, arcname=f"{name}.csv")
            r["sha256_zip"] = sha256(zp_)
        r["desc"] = desc + "; mean |d| vs C19 " + ", ".join(f"{v} {r['vs_C19'][v]['mean_abs']:.4f}" for v in VARS)
        os.remove(f)
        zips[name] = r
        log(name, "sanity", r["sanity_pass"], ck, "zip", r.get("sha256_zip"))

    finish("C20r", f, c20, "C19 with the T58 rollout member replaced by rollout v2 (hour-local tau30 transition fits, "
           "bag over lam {0.03, 0.1, 0.3} x k {75, 150}); same slot weights RH/T 0.15, U 0, V 0.10, same zoo a1 and "
           "U/V gate", None)
    rep["zips"] = zips
    dump()

    # ---- 3. D_v (T63) and the C19m shift
    hs = hours(ts)
    G = M["ZOOA1"].astype(np.float64) - M["SLOT"].astype(np.float64)
    D = np.zeros((8, 70, 35, 4))
    for b, hh in enumerate(range(0, 24, 3)):
        D[b] = G[hs == hh].mean(0)
    del G
    pos = {k: i for i, k in enumerate(ts)}
    parts = sample["id"].str.split("_", expand=True)
    ti = parts[0].map(pos).values.astype(int)
    rr, cc = parts[1].astype(int).values, parts[2].astype(int).values
    Drow = D[hs[ti] // 3, rr, cc, :]
    N = len(sample)
    rep["D"] = {v: {"DD_over_N": float(Drow[:, k] @ Drow[:, k] / N), "mean_D": float(Drow[:, k].mean())}
                for k, v in enumerate(VARS)}

    def shift(c, name):
        """T63 emit: c + sum_v lam_v D_v, rounded to 3 decimals, RH clipped after; returns csv path, DataFrame, clip."""
        sub = pd.DataFrame({"id": sample["id"]})
        clip = 0
        for k, v in enumerate(VARS):
            b = c[v].to_numpy(np.float64)
            x = b + LAM_M[v] * Drow[:, k] if LAM_M[v] != 0 else b.copy()
            x = np.round(x, 3)
            if v == "RH":
                clip = int((x < 0).sum() + (x > 100).sum())
                x = np.clip(x, 0, 100)
            sub[v] = x
        f = f"{OUT}/{name}.csv"
        sub.to_csv(f, index=False)
        return f, pd.read_csv(f), clip

    f, c19m, clip19 = shift(c19, "C19m_rebuilt")
    rep["check3_C19m_rebuild"] = {"csv_sha256": sha256(f), "equals_t63_csv": sha256(f) == C19M_CSV_SHA,
                                  "RH_clipped": clip19}
    os.remove(f)
    log("check3:", json.dumps(rep["check3_C19m_rebuild"]), "D", json.dumps(rep["D"]))
    f, c20m, clip20 = shift(c20, "C20r_m")
    finish("C20r_m", f, c20m, f"C20r + C19m period-mean shift (RH {LAM_M['RH']:+.4f} D_RH, V {LAM_M['V']:+.4f} D_V; "
           f"D_v = test-period mean of ZOOA1 - SLOT of the C19 members; RH clipped, {clip20} values)", ("C19m", c19m))
    zips["C20r_m"]["RH_clipped"] = clip20
    rep["zips"] = zips
    lines = [f"{k}: {r['desc']} | sanity {r['sanity_pass']} | csv sha256 {r['sha256_csv']} | zip sha256 "
             f"{r.get('sha256_zip')}" for k, r in zips.items()]
    open(f"{OUT}/t65_build.txt", "w").write("\n".join(lines) + "\n")
    rep["all_sanity_pass"] = all(r["sanity_pass"] for r in zips.values())
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("DONE", rep["minutes"], "min; all sanity", rep["all_sanity_pass"])
    assert rep["all_sanity_pass"]


if __name__ == "__main__":
    main()
