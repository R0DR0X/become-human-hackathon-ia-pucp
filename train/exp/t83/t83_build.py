"""T83 build (private Kaggle CPU kernel bh-t83-build; T83, S41; rules in train/exp/t83/PREREG.md).  Never submits.

Inputs: kernel outputs bh-t62-build (C19.zip, t62_members.npz) and bh-t66-build v2 (C20d.zip, C20dm.zip, t66_zoo.npz of
add_tau10), all sha256-checked, plus the competition data (00 UTC model refit and the rollout re-run).
  1. C20d and C20dm rebuilt from the members with the t66 zoo ZN; csv sha256 must equal the bh-t66-build csvs.
  2. (C26*) h00 rh_phys=True refitted on all training 00 UTC frames; T/U/V of its test prediction checked against the
     stored H0; the T58 rollout re-run with the rh_phys=False model must match the stored AR (max |d| < 1e-3); then
     the rollout re-run from the rh_phys model (t83_lib.ar_member83, rh_phys=True).
     C26  = assembly with the 00 UTC RH coefficients: zoo 0 (its weight to SLOT), alpha_RH = --alpha-rh, H0 RH from
            the rh_phys model, rollout from the new frame; then the U/V gate (t63_build.rebuild_c19 arithmetic).
     C26m = C26 + the C19m shift (lambda RH -0.2534, V +0.1102; D from the C19 members), RH clipped.
     C26m2 = C26m without the 00 UTC RH part of the shift (RH shifted at 03-21 UTC only; parent decision).
  3. C26v = C20d + lambda_val . D (groups RH 00, RH 03-21, V; --lam-c20d); C26b = C26 + lambda_val(C26) . D (--lam-c26).
  4. per zip: sanity checks and sha256; t83_build.json and <name>.txt.

  python train/exp/t83/t83_build.py --out DIR --cands C26,C26m,C26v,C26b --alpha-rh A \
      --lam-c20d RH00=x,RH03=y,V=z --lam-c26 RH00=x,RH03=y,V=z
"""
import argparse, glob, hashlib, json, os, sys, time, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "t66"), os.path.join(HERE, "..", "t63"), os.path.join(HERE, "..", "t29"),
                os.path.join(HERE, "..", "t58"), os.path.join(HERE, "..", "t25"), os.path.join(HERE, "..", ".."),
                os.path.join(HERE, "..", "..", "nb")]
C19_ZIP_SHA = "9852fa6e7d7ce705e134c75bc7bb30bff15b0a6ad57cac500f85fbfcc64c0734"
MEMBERS_SHA = "4460ea4058f3e397c15ea26015a00e397bebbabe628c2dabec88a029368df9be"
C20D_ZIP_SHA = "95290158cd5a0b93fe498d065218aff40a05a05db50a2dfe41ca573b7b24a790"   # bh-t66-build-add_tau10
C20D_CSV_SHA = "16bc87623115fe60e0341837fe30f72a5f5564040c405da514e4cab3e9e04b42"
C20DM_ZIP_SHA = "b917e806674ab5be5c55331f9d5dee2da24be43185690ff2f442141728b94b96"
C20DM_CSV_SHA = "fa50f3cb2fc5371bdb8faca76835d56ab55b7d126b1f638ad9ec0a2337f8c4f5"
ZOO_SHA = "fa618eeea952076c2f2d29fc5ae74ec1e4598eec2c3be0d11aea7f8e13891b2e"         # bh-t66-build-add_tau10 t66_zoo.npz
LAM_PUB = {"RH": -0.2534, "T": 0.0, "U": 0.0, "V": 0.1102}                          # C19m (L110)
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])
KAPPA, D0 = 0.12, 1.5
GATE_VARS = (2, 3)
ALL_CANDS = ("C26", "C26m", "C26m2", "C26v", "C26b")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def one(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    return hits[0] if hits else None


def parse_lam(s):
    out = {k: float(v) for k, v in (p.split("=") for p in s.split(","))}
    assert set(out) == {"RH00", "RH03", "V"} and all(abs(x) <= 0.5 + 1e-12 for x in out.values()), out
    return out


def rebuild(M, ZA, Cr, H0, AR, R, hours):
    """train/exp/t78/t78_build.rebuild with the coefficients, H0 and AR as parameters (t63_build.rebuild_c19 arithmetic)."""
    tte = M["tte"]
    sc = hours(tte) % 3 == 0
    ts = tte[sc]
    hs = hours(ts)
    alpha = M["coef"][0, :, 3]                                     # C17b alphas: the gate scaling (U/V only)
    SLOT, LGBR = M["SLOT"], M["LGBR"]
    P = R.assemble_coef([SLOT, ZA, LGBR, AR], Cr, H0, ts)
    days = np.array([s[:8] for s in ts])
    ted = sorted(set(np.array([s[:8] for s in tte])))
    dayi = {x: i for i, x in enumerate(ted)}
    drow = np.array([dayi[x] for x in days])
    dte = M["d_test"]
    assert len(dte) == len(ted), (len(dte), len(ted))
    delta_day = KAPPA * np.maximum(0.0, dte - D0)
    shift = np.zeros((len(ts), 4))
    for b, hh in enumerate(range(0, 24, 3)):
        m = hs == hh
        for v in GATE_VARS:
            w0 = Cr[b, v, 0] / (1 - alpha[v]) if b == 0 else Cr[b, v, 0]
            s = np.minimum(delta_day[drow[m]], w0)
            shift[m, v] = s * ((1 - alpha[v]) if b == 0 else 1.0)
    G = ZA - SLOT
    for v in GATE_VARS:
        P[..., v] += (shift[:, v][:, None, None] * G[..., v]).astype(np.float32)
    assert np.isfinite(P).all()
    return P, ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cands", default="", help="comma list from " + ",".join(ALL_CANDS))
    ap.add_argument("--alpha-rh", type=float, default=None)
    ap.add_argument("--lam-c20d", default="")
    ap.add_argument("--lam-c26", default="")
    a = ap.parse_args()
    cands = [c for c in a.cands.split(",") if c]
    assert all(c in ALL_CANDS for c in cands), cands
    need26 = any(c in ("C26", "C26m", "C26m2", "C26b") for c in cands)
    if need26:
        assert a.alpha_rh is not None and 0 <= a.alpha_rh <= 1, a.alpha_rh
    lam20 = parse_lam(a.lam_c20d) if "C26v" in cands else None
    lam26 = parse_lam(a.lam_c26) if "C26b" in cands else None
    t0 = time.time()
    OUT = os.path.abspath(a.out)
    os.makedirs(OUT, exist_ok=True)
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    import pandas as pd
    from common import VARS, hours, find, write_submission
    import bh_repro as R
    import t63_build as T63
    rep = {"cands": cands, "alpha_rh": a.alpha_rh, "lam_c20d": lam20, "lam_c26": lam26, "lam_public": LAM_PUB}
    dump = lambda: json.dump(rep, open(f"{OUT}/t83_build.json", "w"), indent=1, default=float)

    # ---- inputs
    zp, mp, z20, z20m, zz = one("C19.zip"), one("t62_members.npz"), one("C20d.zip"), one("C20dm.zip"), one("t66_zoo.npz")
    rep["inputs"] = {"C19_zip": zp, "members": mp, "C20d_zip": z20, "C20dm_zip": z20m, "t66_zoo": zz,
                     "C19_zip_sha_ok": bool(zp and sha256(zp) == C19_ZIP_SHA),
                     "members_sha_ok": bool(mp and sha256(mp) == MEMBERS_SHA),
                     "C20d_zip_sha_ok": bool(z20 and sha256(z20) == C20D_ZIP_SHA),
                     "C20dm_zip_sha_ok": bool(z20m and sha256(z20m) == C20DM_ZIP_SHA),
                     "t66_zoo_sha_ok": bool(zz and sha256(zz) == ZOO_SHA)}
    log("inputs", json.dumps(rep["inputs"]))
    assert all(v for k, v in rep["inputs"].items() if k.endswith("_ok")), rep["inputs"]
    M = dict(np.load(mp))
    ZN = np.load(zz)["ZN"]
    sample = pd.read_csv(find("sample_submission.csv"))

    def read_zip(p, name):
        with zipfile.ZipFile(p) as z:
            assert z.namelist() == [name], z.namelist()
            with z.open(name) as fh:
                return pd.read_csv(fh)

    c20_ref, c20m_ref = read_zip(z20, "C20d.csv"), read_zip(z20m, "C20dm.csv")

    def checks(c):
        num = c[VARS].to_numpy()
        return {"columns": list(c.columns) == list(sample.columns), "rows": len(c) == len(sample),
                "ids": bool(len(c) == len(sample) and (c["id"].values == sample["id"].values).all()),
                "finite": bool(np.isfinite(num).all()), "no_nan": not c.isna().any().any(),
                "RH_in_0_100": bool(c["RH"].between(0, 100).all()), "n_rows": int(len(c))}

    tte = M["tte"]
    ts = tte[hours(tte) % 3 == 0]
    hs = hours(ts)
    pos = {k: i for i, k in enumerate(ts)}
    parts = sample["id"].str.split("_", expand=True)
    ti = parts[0].map(pos).values
    assert not np.isnan(ti.astype(float)).any()
    ti = ti.astype(int)
    hrow = hs[ti]                                                    # scored hour of each submission row

    def diff(x, y, by_hour=False):
        out = {}
        for v in VARS:
            dd = x[v].values - y[v].values
            out[v] = {"max_abs": float(np.abs(dd).max()), "mean_abs": float(np.abs(dd).mean()),
                      "mean_delta": float(dd.mean())}
            if by_hour:
                out[v]["mean_abs_00"] = float(np.abs(dd[hrow == 0]).mean())
                out[v]["mean_abs_03_21"] = float(np.abs(dd[hrow != 0]).mean())
                out[v]["mean_delta_00"] = float(dd[hrow == 0].mean())
        return out

    # ---- D (C19 members) and the shifts
    G = M["ZOOA1"].astype(np.float64) - M["SLOT"].astype(np.float64)
    Dm = np.stack([G[hs == hh].mean(0) for hh in range(0, 24, 3)])
    del G
    Drow = Dm[hs[ti] // 3, parts[1].astype(int).values, parts[2].astype(int).values, :]
    rep["D_stats"] = {"mean_D_RH00": float(Drow[hrow == 0, 0].mean()), "mean_D_RH03": float(Drow[hrow != 0, 0].mean()),
                      "mean_D_V": float(Drow[:, 3].mean())}

    def shifted(base_df, lam_rows):
        """t66_build.shifted with per-row lambdas {var: (N,) or scalar}: base + lam D, rounded to 3 decimals, RH clipped."""
        sub = pd.DataFrame({"id": sample["id"]})
        clip = 0
        for k, v in enumerate(VARS):
            x = base_df[v].to_numpy(np.float64)
            lv = lam_rows.get(v, 0.0)
            x = x + lv * Drow[:, k] if np.any(lv != 0) else x.copy()
            x = np.round(x, 3)
            if v == "RH":
                clip = int(((x < 0) | (x > 100)).sum())
                x = np.clip(x, 0, 100)
            sub[v] = x
        return sub, clip

    def lam_groups(lam):
        return {"RH": np.where(hrow == 0, lam["RH00"], lam["RH03"]), "V": lam["V"]}

    # ---- 1. C20d / C20dm rebuild
    Cr19 = T63.rollout_coef(M["coef"], W_R19)
    f = f"{OUT}/_tmp.csv"
    P20, ts2 = rebuild(M, ZN, Cr19, M["H0"], M["AR"], R, hours)
    assert (ts2 == ts).all()
    write_submission(P20, ts, f)
    del P20
    s20 = sha256(f)
    c20 = pd.read_csv(f)
    os.remove(f)
    s20m_df, clip20 = shifted(c20, {"RH": LAM_PUB["RH"], "V": LAM_PUB["V"]})
    s20m_df.to_csv(f, index=False)
    s20m = sha256(f)
    c20m = pd.read_csv(f)
    os.remove(f)
    rep["C20d_rebuild"] = {"csv_sha256": s20, "equals_zip_csv": s20 == C20D_CSV_SHA,
                           "max_abs_vs_zip": {v: x["max_abs"] for v, x in diff(c20, c20_ref).items()}}
    rep["C20dm_rebuild"] = {"csv_sha256": s20m, "equals_zip_csv": s20m == C20DM_CSV_SHA, "RH_clip": clip20,
                            "max_abs_vs_zip": {v: x["max_abs"] for v, x in diff(c20m, c20m_ref).items()}}
    log("C20d rebuild:", json.dumps(rep["C20d_rebuild"]), "C20dm rebuild:", json.dumps(rep["C20dm_rebuild"]))
    dump()
    assert rep["C20d_rebuild"]["equals_zip_csv"] and rep["C20dm_rebuild"]["equals_zip_csv"]

    zips = {}

    def emit(name, df, refs, desc, extra=None):
        f = f"{OUT}/{name}.csv"
        df.to_csv(f, index=False)
        c = pd.read_csv(f)
        ck = checks(c)
        r = {"checks": ck, **{f"vs_{k}": diff(c, x, by_hour=True) for k, x in refs.items()},
             "means": {v: float(c[v].mean()) for v in VARS}, "sha256_csv": sha256(f), **(extra or {})}
        r["sanity_pass"] = all(v for k, v in ck.items() if k != "n_rows")
        if r["sanity_pass"]:
            zp_ = f"{OUT}/{name}.zip"
            with zipfile.ZipFile(zp_, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
                z.write(f, arcname=f"{name}.csv")
            r["sha256_zip"] = sha256(zp_)
        k0 = next(iter(refs))
        mabs = r[f"vs_{k0}"]
        r["desc"] = desc + f"; mean |{name}-{k0}| " + ", ".join(f"{v} {mabs[v]['mean_abs']:.4f}" for v in VARS)
        open(f"{OUT}/{name}.txt", "w").write(f"{name}: {r['desc']} | sanity {r['sanity_pass']} | csv sha256 "
                                             f"{r['sha256_csv']} | zip sha256 {r.get('sha256_zip')}\n")
        os.remove(f)
        zips[name] = r
        rep["zips"] = zips
        dump()
        log(name, "sanity", ck, "zip", r.get("sha256_zip"))
        return c

    # ---- 2. C26 (item 1)
    c26 = None
    if need26:
        import zoo
        import h00 as H
        import t58_lib as T58
        import t54_lib as A
        import t83_lib as T83
        from common import gfs_to_wrf
        ta = time.time()
        ctx = zoo.Context()
        d = ctx.d
        assert (ctx.t[ctx.ntr:] == tte).all()
        Xg = ctx.G[:ctx.ntr].reshape(ctx.ntr, 70, 35, 4)
        li = ctx.lag_rows(A.AR_LAGS)
        mdl = R.fit_h00(d)                                                        # rh_phys False (notebook model)
        mdlp = H.fit_h00(d, gfs_to_wrf(d["Xtr"], d), hours(d["ttr"]) == 0, lam=0.01, rh_phys=True)
        H0o, H0p = R.predict_h00(mdl, d), R.predict_h00(mdlp, d)
        rep["h00"] = {"refit_vs_stored_H0_max_abs": np.abs(H0o - M["H0"]).max((0, 1, 2)).tolist(),
                      "phys_vs_stored_H0_max_abs": np.abs(H0p - M["H0"]).max((0, 1, 2)).tolist(),
                      "phys_minus_stored_RH_mean": float((H0p[..., 0] - M["H0"][..., 0]).mean()),
                      "phys_vs_stored_RH_mean_abs": float(np.abs(H0p[..., 0] - M["H0"][..., 0]).mean())}
        assert max(rep["h00"]["phys_vs_stored_H0_max_abs"][1:]) < 1e-3, rep["h00"]
        H0n = M["H0"].copy()
        H0n[..., 0] = H0p[..., 0]                                                 # only RH changes (T/U/V stored)
        B, out, info = T83.ar_member83(ctx, d, Xg, "full", mdl, li, H, rh_phys=False)
        Pa, nfill = T58.ar_fields(B, out, ts, M["ZOO5"])               # fill = zoo5 (t62_build)
        Pa[..., 0] = np.clip(Pa[..., 0], 0, 100)
        Bp, outp, infop = T83.ar_member83(ctx, d, Xg, "full", mdlp, li, H, rh_phys=True)
        Pp, nfillp = T58.ar_fields(Bp, outp, ts, M["ZOO5"])
        Pp[..., 0] = np.clip(Pp[..., 0], 0, 100)
        assert np.isfinite(Pp).all()
        rep["rollout"] = {"rerun_vs_stored_AR_max_abs": np.abs(Pa - M["AR"]).max((0, 1, 2)).tolist(),
                          "phys_minus_stored_AR_mean_abs": np.abs(Pp - M["AR"]).mean((0, 1, 2)).tolist(),
                          "lam": [info["lam"], infop["lam"]], "filled": [nfill, nfillp], "seconds": round(time.time() - ta, 1)}
        log("h00 / rollout:", json.dumps({k: rep[k] for k in ("h00", "rollout")}, default=float))
        dump()
        assert max(rep["rollout"]["rerun_vs_stored_AR_max_abs"]) < 1e-3, rep["rollout"]
        del ctx, Xg, B, out, Bp, outp, Pa
        Cr26 = Cr19.copy()
        a17 = M["coef"][0, 0, 3]
        w = Cr19[0, 0, :4] / (1 - a17)                                             # [SLOT, zoo, LGBr, AR] at 00 UTC
        assert abs(w.sum() - 1) < 1e-9
        w[0] += w[1]
        w[1] = 0.0
        Cr26[0, 0, :4] = (1 - a.alpha_rh) * w
        Cr26[0, 0, 4] = a.alpha_rh
        assert np.allclose(Cr26[0].sum(1), 1) and np.array_equal(Cr26[1:], Cr19[1:]) and np.array_equal(Cr26[0, 1:], Cr19[0, 1:])
        rep["coef_C26_00UTC_RH"] = Cr26[0, 0].tolist()
        P26, _ = rebuild(M, ZN, Cr26, H0n, Pp, R, hours)
        f = f"{OUT}/C26.csv"
        write_submission(P26, ts, f)
        del P26
        c26 = pd.read_csv(f)
        os.remove(f)
        if "C26" in cands:
            emit("C26", c26, {"C20d": c20},
                 f"C20d with the 00 UTC RH rebuild (T83 item 1): h00 rh_phys=True, zoo weight 0 at 00 UTC RH (to the "
                 f"U-Net slot), alpha_RH {a.alpha_rh:.4f} (V1 u V2 fit), rollout re-run from the rh_phys 00 UTC frame")
        if "C26m" in cands:
            s, clip = shifted(c26, {"RH": LAM_PUB["RH"], "V": LAM_PUB["V"]})
            emit("C26m", s, {"C20dm": c20m, "C26": c26},
                 "C26 + the C19m public shift (lambda RH -0.2534, V +0.1102, D from the C19 members); RH clipped",
                 {"RH_clip": clip})
        if "C26m2" in cands:                                   # parent decision after T83: no 00 UTC RH shift
            s, clip = shifted(c26, {"RH": np.where(hrow == 0, 0.0, LAM_PUB["RH"]), "V": LAM_PUB["V"]})
            emit("C26m2", s, {"C26": c26, "C20dm": c20m},
                 "C26 + the C19m public shift without its 00 UTC RH part (RH -0.2534 D_RH at 03-21 UTC only, 0 at "
                 "00 UTC; V +0.1102 D_V at all hours; D from the C19 members); RH clipped", {"RH_clip": clip})

    # ---- 3. item 2 candidates
    if "C26v" in cands:
        s, clip = shifted(c20, lam_groups(lam20))
        emit("C26v", s, {"C20d": c20, "C20dm": c20m},
             "C20d + lambda_val . D (T83 item 2, fitted on V1 u V2 labels: " + ", ".join(f"{k} {v:+.4f}" for k, v in lam20.items())
             + "; D from the C19 members as C20dm); RH clipped", {"RH_clip": clip})
    if "C26b" in cands:
        assert c26 is not None
        s, clip = shifted(c26, lam_groups(lam26))
        emit("C26b", s, {"C26": c26, "C20d": c20},
             "C26 + lambda_val(C26) . D (T83 items 1 and 2: " + ", ".join(f"{k} {v:+.4f}" for k, v in lam26.items())
             + "); RH clipped", {"RH_clip": clip})
    rep["all_sanity_pass"] = all(r["sanity_pass"] for r in zips.values())
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("DONE", rep["minutes"], "min; all sanity", rep["all_sanity_pass"])
    assert rep["all_sanity_pass"]


if __name__ == "__main__":
    main()
