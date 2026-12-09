"""T85 build (private Kaggle CPU kernel bh-t85-build; odd/tasks/model-iteration.md T85, S41, S42; train/exp/t85/PREREG.md).
Never submits.

Inputs (sha256-checked): kernel outputs bh-t62-build (t62_members.npz: scored-row SLOT, ZOO5, ZOOA1, LGBR, AR, H0, tte,
coef, d_test) and bh-t66-build v2 = add_tau10 (C20d.zip, C20dm.zip, t66_zoo.npz with the C20d zoo slot ZN), plus the
competition data for the rollout refit.
  1. C20d rebuilt from the members with ZN (train/exp/t78/t78_build.rebuild arithmetic) and C20dm = C20d + the C19m shift
     (lambda RH -0.2534, V +0.1102, D from the C19 members); csv sha256 must equal the bh-t66-build csvs.
  2. R on the test period with the full-data T58 procedure (t85_lib.Fold, start states = the stored test 00 UTC model
     frames H0); must reproduce the stored AR (max |delta| < 1e-3).
  3. R of --option on the full data; --version rht keeps the stored AR in U and V.
  4. C27r = C20d with that R, C27rm = C27r + the C19m shift (RH clipped); sanity checks, U (and for rht V) identical to
     C20d / C20dm, sha256 of csv and zip; t85_build.json, C27r.txt, C27rm.txt.

  python train/exp/t85/t85_build.py --out /kaggle/working/out --option L01 --version full
"""
import argparse, glob, hashlib, json, os, sys, time, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "t66"), os.path.join(HERE, "..", "t63"), os.path.join(HERE, "..", "t58"),
                os.path.join(HERE, "..", "t29"), os.path.join(HERE, "..", "t25"), os.path.join(HERE, "..", ".."),
                os.path.join(HERE, "..", "..", "nb")]
MEMBERS_SHA = "4460ea4058f3e397c15ea26015a00e397bebbabe628c2dabec88a029368df9be"
C19M_CSV_SHA = "509989b3e17080e0ac4547bc16afde2f7b260e0411b2f690e7024893bcca6315"
C20D_ZIP_SHA = "95290158cd5a0b93fe498d065218aff40a05a05db50a2dfe41ca573b7b24a790"   # bh-t66-build-add_tau10
C20D_CSV_SHA = "16bc87623115fe60e0341837fe30f72a5f5564040c405da514e4cab3e9e04b42"
C20DM_ZIP_SHA = "b917e806674ab5be5c55331f9d5dee2da24be43185690ff2f442141728b94b96"
C20DM_CSV_SHA = "fa50f3cb2fc5371bdb8faca76835d56ab55b7d126b1f638ad9ec0a2337f8c4f5"
ZOO_SHA = "fa618eeea952076c2f2d29fc5ae74ec1e4598eec2c3be0d11aea7f8e13891b2e"        # t66_zoo.npz (add_tau10)
LAM = {"RH": -0.2534, "T": 0.0, "U": 0.0, "V": 0.1102}          # C19m (L110)
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])                         # t62_build.W_R19
KAPPA, D0 = 0.12, 1.5
GATE_VARS = (2, 3)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def one(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    return hits[0] if hits else None


def rebuild(M, ZA, AR, wv, R, hours):
    """train/exp/t78/t78_build.rebuild with the rollout member AR as a parameter."""
    import t63_build as T63
    tte = M["tte"]
    sc = hours(tte) % 3 == 0
    ts = tte[sc]
    hs = hours(ts)
    coef = M["coef"]
    alpha = coef[0, :, 3]
    SLOT, LGBR = M["SLOT"], M["LGBR"]
    Cr = T63.rollout_coef(coef, wv)
    P = R.assemble_coef([SLOT, ZA, LGBR, AR], Cr, M["H0"], ts)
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
    import t85_lib as T
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--option", required=True, choices=[o for o in T.OPTIONS if o != "L003"])
    ap.add_argument("--version", required=True, choices=["full", "rht"])
    a = ap.parse_args()
    t0 = time.time()
    OUT = os.path.abspath(a.out)
    os.makedirs(OUT, exist_ok=True)
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    import pandas as pd
    from common import VARS, hours, find, write_submission
    import bh_repro as R
    import t54_lib as A
    import t58_lib as R58
    import zoo
    import h00 as H
    rep = {"option": a.option, "version": a.version, "lam_shift": LAM}
    dump = lambda: json.dump(rep, open(f"{OUT}/t85_build.json", "w"), indent=1, default=float)

    # ---- inputs
    mp, zp = one("t62_members.npz"), one("t66_zoo.npz")
    z20, z20m = one("C20d.zip"), one("C20dm.zip")
    rep["inputs"] = {"members": mp, "zoo": zp, "C20d_zip": z20, "C20dm_zip": z20m}
    ok = {"members": bool(mp and sha256(mp) == MEMBERS_SHA), "zoo": bool(zp and sha256(zp) == ZOO_SHA),
          "C20d_zip": bool(z20 and sha256(z20) == C20D_ZIP_SHA), "C20dm_zip": bool(z20m and sha256(z20m) == C20DM_ZIP_SHA)}
    rep["inputs_sha_ok"] = ok
    log("inputs", json.dumps(rep["inputs"]), json.dumps(ok))
    assert all(ok.values()), ok
    M = dict(np.load(mp))
    Zf = np.load(zp)
    assert str(Zf["config"]) == "add_tau10", Zf["config"]
    ZN = Zf["ZN"]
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

    def diff(x, y):
        return {v: {"max_abs": float(np.abs(x[v].values - y[v].values).max()),
                    "mean_abs": float(np.abs(x[v].values - y[v].values).mean()),
                    "mean_delta": float((x[v].values - y[v].values).mean())} for v in VARS}

    tte = M["tte"]
    sc = hours(tte) % 3 == 0
    ts = tte[sc]
    hs = hours(ts)
    assert np.array_equal(Zf["tte_scored"], ts)
    G = M["ZOOA1"].astype(np.float64) - M["SLOT"].astype(np.float64)
    Dm = np.stack([G[hs == hh].mean(0) for hh in range(0, 24, 3)])
    del G
    pos = {k: i for i, k in enumerate(ts)}
    parts = sample["id"].str.split("_", expand=True)
    ti = parts[0].map(pos).values
    assert not np.isnan(ti.astype(float)).any()
    ti = ti.astype(int)
    Drow = Dm[hs[ti] // 3, parts[1].astype(int).values, parts[2].astype(int).values, :]

    def shifted(base_df):
        """t66_build.shifted: base + lam_v D_v, rounded to 3 decimals, RH clipped afterwards."""
        sub = pd.DataFrame({"id": sample["id"]})
        clip = 0
        for k, v in enumerate(VARS):
            x = base_df[v].to_numpy(np.float64)
            x = x + LAM[v] * Drow[:, k] if LAM[v] != 0 else x.copy()
            x = np.round(x, 3)
            if v == "RH":
                clip = int(((x < 0) | (x > 100)).sum())
                x = np.clip(x, 0, 100)
            sub[v] = x
        return sub, clip

    def assemble(AR, f):
        P, ts2 = rebuild(M, ZN, AR, W_R19, R, hours)
        assert (ts2 == ts).all()
        write_submission(P, ts, f)
        del P
        return pd.read_csv(f)

    # ---- 1. C20d / C20dm rebuild checks
    f = f"{OUT}/_tmp.csv"
    c20 = assemble(M["AR"], f)
    s20 = sha256(f)
    os.remove(f)
    s20m_df, clip20 = shifted(c20)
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
    del c20, c20m, s20m_df

    # ---- 2. full-data rollout context; reproduce the stored AR
    tr0 = time.time()
    ctx = zoo.Context()
    assert (ctx.t[ctx.ntr:] == tte).all()
    d = ctx.d
    Xg = ctx.G[:ctx.ntr].reshape(ctx.ntr, 70, 35, 4)
    li = ctx.lag_rows(A.AR_LAGS)
    h0rows = hours(tte) == 0
    assert len(M["H0"]) == int(h0rows.sum())
    z0 = dict(zip(A.day_of(tte[h0rows]), M["H0"]))
    FD = T.Fold(ctx, d, Xg, "full", li, H, z0_pred=z0)
    lam58 = FD.lam_t58()

    def fields(S):
        P_, nf = R58.ar_fields(FD.B, FD.out_dict(S), ts, M["ZOO5"])
        P_[..., 0] = np.clip(P_[..., 0], 0, 100)
        assert np.isfinite(P_).all()
        return P_, nf

    AR0, nf0 = fields(FD.predict(FD.model(lam58)))
    rep["R_check"] = {"lam_T58_full": lam58, "filled": nf0, "days_without_00": FD.days_no0,
                      "missing_hours": FD.miss_pred,
                      "max_abs_vs_stored_AR": np.abs(AR0 - M["AR"]).max((0, 1, 2)).tolist(),
                      "inner_curve_total": {str(k): float(v.sum()) for k, v in FD.inner_curve().items()}}
    log("R check:", json.dumps(rep["R_check"], default=float))
    dump()
    assert max(rep["R_check"]["max_abs_vs_stored_AR"]) < 1e-3, rep["R_check"]

    # ---- 3. option
    o = a.option
    info = {}
    if o in ("L01", "L03"):
        lam = {"L01": 0.1, "L03": 0.3}[o]
        S = FD.predict(FD.model(lam))
        info["lam"] = lam
    elif o == "Lbag":
        S = sum(FD.predict(FD.model(lam)) for lam in T.FIXED) / 3.0
        info["lam"] = list(T.FIXED)
    elif o == "Lvar":
        lv = FD.lam_var()
        S = FD.predict(FD.model_var(lv))
        info["lam"] = lv
    else:
        ld, curve = FD.lam_dagger()
        ms, sizes = FD.dagger("all", ld)
        S = FD.predict(ms[-1])
        info.update(lam=ld, dagger_inner_curve=curve, dagger_rows=sizes)
    ARn, nfn = fields(S)
    if a.version == "rht":
        ARn[..., 2:] = M["AR"][..., 2:]
    info["filled"] = nfn
    info["mean_abs_vs_stored_AR"] = np.abs(ARn - M["AR"]).mean((0, 1, 2)).tolist()
    info["minutes_rollout"] = round((time.time() - tr0) / 60, 2)
    rep["R_option"] = info
    log("R option:", json.dumps(info, default=float))
    dump()
    del ctx, FD

    # ---- 4. C27r / C27rm
    zips = {}
    desc_opt = {"L01": "fixed lambda 0.1", "L03": "fixed lambda 0.3", "Lbag": "equal bag of lambda 0.03 / 0.1 / 0.3",
                "Lvar": f"lambda per output variable {info['lam']} (chosen on the last 14 training days)",
                "DAg": f"DAgger 3 rounds, lambda {info['lam']} (chosen on the last 14 training days)"}[o]
    scope = "RH/T only (U/V rollout as C20d)" if a.version == "rht" else "all rollout channels (U weight 0)"

    def emit(name, path, base_df, base_name, desc, extra=None):
        c = pd.read_csv(path)
        ck = checks(c)
        ck["U_identical_to_" + base_name] = bool(np.array_equal(c["U"].values, base_df["U"].values))
        if a.version == "rht":
            ck["V_identical_to_" + base_name] = bool(np.array_equal(c["V"].values, base_df["V"].values))
        r = {"checks": ck, f"vs_{base_name}": diff(c, base_df), "means": {v: float(c[v].mean()) for v in VARS},
             "sha256_csv": sha256(path), **(extra or {})}
        r["sanity_pass"] = all(v for k, v in ck.items() if k != "n_rows")
        if r["sanity_pass"]:
            zp_ = f"{OUT}/{name}.zip"
            with zipfile.ZipFile(zp_, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
                z.write(path, arcname=f"{name}.csv")
            r["sha256_zip"] = sha256(zp_)
        mabs = r[f"vs_{base_name}"]
        r["desc"] = desc + f"; mean |{name}-{base_name}| " + ", ".join(f"{v} {mabs[v]['mean_abs']:.4f}" for v in VARS)
        open(f"{OUT}/{name}.txt", "w").write(f"{name}: {r['desc']} | sanity {r['sanity_pass']} | csv sha256 "
                                             f"{r['sha256_csv']} | zip sha256 {r.get('sha256_zip')}\n")
        os.remove(path)
        zips[name] = r
        log(name, "sanity", ck, "zip", r.get("sha256_zip"))
        rep["zips"] = zips
        dump()
        return c

    f = f"{OUT}/C27r.csv"
    c = assemble(ARn, f)
    emit("C27r", f, c20_ref, "C20d", f"C20d with the rollout member R refitted with {desc_opt}, applied to {scope}; "
         f"slot weights RH/T 0.15, U 0, V 0.10 as C20d; everything else as C20d (T85 option {o}/{a.version})")
    sm, clip = shifted(c)
    sm.to_csv(f"{OUT}/C27rm.csv", index=False)
    emit("C27rm", f"{OUT}/C27rm.csv", c20m_ref, "C20dm",
         "C27r + the C19m period-mean shift (lambda RH -0.2534, V +0.1102, D from the C19 members; RH clipped)",
         {"RH_clip": clip})
    rep["all_sanity_pass"] = all(r["sanity_pass"] for r in zips.values())
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("DONE", rep["minutes"], "min; all sanity", rep["all_sanity_pass"])
    assert rep["all_sanity_pass"]


if __name__ == "__main__":
    main()
