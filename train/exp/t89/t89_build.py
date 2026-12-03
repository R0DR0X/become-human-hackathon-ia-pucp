"""T89 build (private Kaggle CPU kernel bh-t89-build; odd/tasks/model-iteration.md T89, S41, S42; rules in
train/exp/t89/PREREG.md).  Never submits.

Inputs (sha256-checked): bh-t62-build t62_members.npz (scored-row SLOT, ZOOA1, LGBR, AR, H0, tte, coef, d_test) and
bh-t66-build v2 (add_tau10) t66_zoo.npz (ZN); competition data (00 UTC rh_phys refit, rollout re-run, zoo refits).
  1. C26 rebuilt as t83_build (h00 rh_phys refit, rollout re-run from it, zoo 0 at 00 UTC RH, alpha_RH 0.7049391116252829)
     and C26m2 (C26 + the C19m shift without its 00 UTC RH part); csv sha256 must equal the bh-t83-build csvs.
  2. (if candidates) zoo refit on all training days with t89_lib.member89 (base / tau10 checked against ZOOA1 / ZN at
     03-21 UTC; anchor gamma*), level-invariant member refit.
  3. per candidate (subset of a, b, c): C28<items> = C26 + the items (PREREG order a -> c -> b); C28<items>m2 = C28<items>
     + the C26m2 shift; sanity checks, U/V identical to C26 / C26m2, sha256 of csv and zip; t89_build.json, <name>.txt.

  python train/exp/t89/t89_build.py --out DIR --cands a,c [--gamma 3 --kappa 0.5 --li-w 0.15]   (--cands none: checks)
"""
import argparse, glob, hashlib, json, os, sys, time, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "t83"), os.path.join(HERE, "..", "t66"), os.path.join(HERE, "..", "t63"),
                os.path.join(HERE, "..", "t29"), os.path.join(HERE, "..", "t58"), os.path.join(HERE, "..", "t25"),
                os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "..", "nb")]
MEMBERS_SHA = "4460ea4058f3e397c15ea26015a00e397bebbabe628c2dabec88a029368df9be"
ZOO66_SHA = "fa618eeea952076c2f2d29fc5ae74ec1e4598eec2c3be0d11aea7f8e13891b2e"         # bh-t66-build-add_tau10
C26_CSV_SHA = "3ef9a8888a661ff2e59cbd9d6ef0ee6c91b54f5f62737451f700373888148709"      # bh-t83-build C26.txt
C26M2_CSV_SHA = "f806af19b27efc9fd1d15418e94df292a8e3e656dc961114d5a209dd1021a6e0"    # bh-t83-build C26m2.txt
ALPHA_RH = 0.7049391116252829                                                         # bh-t83-val alpha_build
LAM_PUB = {"RH": -0.2534, "T": 0.0, "U": 0.0, "V": 0.1102}                            # C19m (L110)
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])
DESC = {"a": "anchor-regression zoo composite (10-day block anchors, gamma {g}) added to the zoo at 03-21 UTC (RH/T)",
        "b": "vapour-pressure-consistent RH (RH * [es(T_RHw)/es(T_blend)]^{k})",
        "c": "level-invariant hour-local ridge (HLd_tau30 design on domain anomalies) at w {w} on RH/T 03-21 UTC"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def one(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cands", required=True, help="comma list of subsets of 'abc' (bh-t89-val build_args) or none")
    ap.add_argument("--gamma", type=float, default=None)
    ap.add_argument("--kappa", type=float, default=None)
    ap.add_argument("--li-w", type=float, default=None)
    a = ap.parse_args()
    cands = [] if a.cands == "none" else a.cands.split(",")
    assert all(c and set(c) <= set("abc") and len(set(c)) == len(c) for c in cands), cands
    used = set("".join(cands))
    import t89_lib as K
    assert "a" not in used or a.gamma in K.GAMMAS, a.gamma
    assert "b" not in used or a.kappa in K.KAPPAS, a.kappa
    assert "c" not in used or a.li_w == K.LI_W, a.li_w
    t0 = time.time()
    OUT = os.path.abspath(a.out)
    os.makedirs(OUT, exist_ok=True)
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    import pandas as pd
    from common import VARS, hours, find, write_submission, gfs_to_wrf
    import bh_repro as R
    import t63_build as T63
    import t83_build as T83B
    import t83_lib as T83
    import t66_lib as D6
    import t58_lib as T58
    import t54_lib as A
    import zoo
    import h00 as H
    rep = {"cands": cands, "gamma": a.gamma, "kappa": a.kappa, "li_w": a.li_w, "alpha_rh": ALPHA_RH,
           "lam_public": LAM_PUB}
    dump = lambda: json.dump(rep, open(f"{OUT}/t89_build.json", "w"), indent=1, default=float)

    # ---- inputs
    paths = {"members": one("t62_members.npz"), "zoo66": one("t66_zoo.npz")}
    want = {"members": MEMBERS_SHA, "zoo66": ZOO66_SHA}
    for k, p in paths.items():
        assert p and sha256(p) == want[k], f"{k} missing or wrong: {p}"
    rep["inputs"] = paths
    M = dict(np.load(paths["members"]))
    ZN = np.load(paths["zoo66"])["ZN"]
    ZA = M["ZOOA1"]
    sample = pd.read_csv(find("sample_submission.csv"))
    tte = M["tte"]
    ts = tte[hours(tte) % 3 == 0]
    hs = hours(ts)
    m03 = hs != 0
    pos = {k: i for i, k in enumerate(ts)}
    parts = sample["id"].str.split("_", expand=True)
    ti = parts[0].map(pos).values
    assert not np.isnan(ti.astype(float)).any()
    ti = ti.astype(int)
    hrow = hs[ti]
    G = M["ZOOA1"].astype(np.float64) - M["SLOT"].astype(np.float64)
    Dm = np.stack([G[hs == hh].mean(0) for hh in range(0, 24, 3)])
    del G
    Drow = Dm[hs[ti] // 3, parts[1].astype(int).values, parts[2].astype(int).values, :]
    lam_m2 = {"RH": np.where(hrow == 0, 0.0, LAM_PUB["RH"]), "V": LAM_PUB["V"]}

    def shifted(base_df, lam_rows):
        """t83_build.shifted: base + lam D, rounded to 3 decimals, RH clipped."""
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

    def checks(c):
        num = c[VARS].to_numpy()
        return {"columns": list(c.columns) == list(sample.columns), "rows": len(c) == len(sample),
                "ids": bool(len(c) == len(sample) and (c["id"].values == sample["id"].values).all()),
                "finite": bool(np.isfinite(num).all()), "no_nan": not c.isna().any().any(),
                "RH_in_0_100": bool(c["RH"].between(0, 100).all()), "n_rows": int(len(c))}

    def diff(x, y):
        out = {}
        for v in VARS:
            dd = x[v].values - y[v].values
            out[v] = {"max_abs": float(np.abs(dd).max()), "mean_abs": float(np.abs(dd).mean()),
                      "mean_delta": float(dd.mean()), "mean_abs_00": float(np.abs(dd[hrow == 0]).mean()),
                      "mean_abs_03_21": float(np.abs(dd[hrow != 0]).mean())}
        return out

    def to_df(P):
        f = f"{OUT}/_tmp.csv"
        write_submission(P, ts, f)
        s = sha256(f)
        c = pd.read_csv(f)
        os.remove(f)
        return c, s

    # ---- 1. C26 / C26m2 rebuild (t83_build arithmetic)
    ta = time.time()
    ctx = zoo.Context()
    d = ctx.d
    assert (ctx.t[ctx.ntr:] == tte).all()
    Xg = ctx.G[:ctx.ntr].reshape(ctx.ntr, 70, 35, 4)
    li = ctx.lag_rows(A.AR_LAGS)
    mdlp = H.fit_h00(d, gfs_to_wrf(d["Xtr"], d), hours(d["ttr"]) == 0, lam=0.01, rh_phys=True)
    H0p = R.predict_h00(mdlp, d)
    rep["h00_phys_vs_stored_H0_max_abs"] = np.abs(H0p - M["H0"]).max((0, 1, 2)).tolist()
    assert max(rep["h00_phys_vs_stored_H0_max_abs"][1:]) < 1e-3, rep
    H0n = M["H0"].copy()
    H0n[..., 0] = H0p[..., 0]
    Bp, outp, infop = T83.ar_member83(ctx, d, Xg, "full", mdlp, li, H, rh_phys=True)
    Pp, nfillp = T58.ar_fields(Bp, outp, ts, M["ZOO5"])
    Pp[..., 0] = np.clip(Pp[..., 0], 0, 100)
    assert np.isfinite(Pp).all()
    rep["rollout"] = {"lam": infop["lam"], "filled": nfillp, "seconds": round(time.time() - ta, 1)}
    del Xg, Bp, outp
    Cr19 = T63.rollout_coef(M["coef"], W_R19)
    Cr26 = Cr19.copy()
    a17 = M["coef"][0, 0, 3]
    w = Cr19[0, 0, :4] / (1 - a17)
    assert abs(w.sum() - 1) < 1e-9
    w[0] += w[1]
    w[1] = 0.0
    Cr26[0, 0, :4] = (1 - ALPHA_RH) * w
    Cr26[0, 0, 4] = ALPHA_RH
    rep["coef_C26_00UTC_RH"] = Cr26[0, 0].tolist()
    P26, ts2 = T83B.rebuild(M, ZN, Cr26, H0n, Pp, R, hours)
    assert (ts2 == ts).all()
    c26, s26 = to_df(P26)
    f = f"{OUT}/_tmp.csv"
    s26m2_df, clip_m2 = shifted(c26, lam_m2)
    s26m2_df.to_csv(f, index=False)
    s26m2 = sha256(f)
    c26m2 = pd.read_csv(f)
    os.remove(f)
    rep["C26_rebuild"] = {"csv_sha256": s26, "equals_t83": s26 == C26_CSV_SHA}
    rep["C26m2_rebuild"] = {"csv_sha256": s26m2, "equals_t83": s26m2 == C26M2_CSV_SHA, "RH_clip": clip_m2}
    log("rollout", json.dumps(rep["rollout"]), "C26", json.dumps(rep["C26_rebuild"]), "C26m2",
        json.dumps(rep["C26m2_rebuild"]))
    dump()
    assert rep["C26_rebuild"]["equals_t83"] and rep["C26m2_rebuild"]["equals_t83"], "C26 / C26m2 rebuild mismatch"
    if not cands:
        rep["minutes"] = round((time.time() - t0) / 60, 2)
        dump()
        log("DONE (rebuild checks only)")
        return

    # ---- 2. refits
    tri, pri = ctx.rows("full")
    msc = hours(ctx.t[pri]) % 3 == 0
    assert (ctx.t[pri][msc] == ts).all()
    if "a" in used:
        tz = time.time()
        an = K.anc_name(a.gamma)
        mem = {}
        for n in D6.Z5:
            t1 = time.time()
            o = K.member89(ctx, tri, pri, ["base", "tau10", an], **zoo.ZOO[n])
            mem[n] = {k: v[msc][m03] for k, v in o.items()}
            del o
            log(f"member89 {n} {round(time.time() - t1, 1)} s")
        zb = D6.mean_members([mem[n]["base"] for n in D6.Z5])
        DX = D6.mean_members([mem[n]["tau10"] for n in D6.Z5])
        AX = D6.mean_members([mem[n][an] for n in D6.Z5])
        z10 = D6.clip_rh((np.float32(5) * ZA[m03] + DX) / np.float32(6))
        rep["zoo_refit"] = {"base_vs_ZOOA1_03_21_max_abs": np.abs(zb - ZA[m03]).max((0, 1, 2)).tolist(),
                            "tau10_add_vs_ZN_03_21_max_abs": np.abs(z10 - ZN[m03]).max((0, 1, 2)).tolist(),
                            "minutes": round((time.time() - tz) / 60, 2)}
        log("zoo refit", json.dumps(rep["zoo_refit"]))
        assert max(rep["zoo_refit"]["base_vs_ZOOA1_03_21_max_abs"]) < 1e-2, rep["zoo_refit"]
        assert max(rep["zoo_refit"]["tau10_add_vs_ZN_03_21_max_abs"]) < 1e-2, rep["zoo_refit"]
        Zc = D6.clip_rh((np.float32(5) * ZA[m03] + DX + AX) / np.float32(7))
        ZNa = ZN.copy()
        ZNa[m03, ..., :2] = Zc[..., :2]
        dz = ZNa[m03][..., :2] - ZN[m03][..., :2]
        rep["zoo_RH_T_change_03_21"] = {"mean": dz.mean((0, 1, 2)).tolist(), "mean_abs": np.abs(dz).mean((0, 1, 2)).tolist()}
        del mem, zb, DX, AX, z10, Zc, dz
    if "c" in used:
        tl = time.time()
        actx = K.anomaly_ctx(ctx)
        LI = K.li_member(actx, tri, pri)[msc]
        del actx
        assert np.isfinite(LI[m03]).all()
        rep["li_member"] = {"seconds": round(time.time() - tl, 1),
                            "anomaly_sd_RH_T": LI[m03][..., :2].std((0, 1, 2)).tolist()}
        log("LI member", json.dumps(rep["li_member"]))
    del ctx
    dump()

    # ---- 3. candidates
    zips = {}

    def emit(name, df, base_df, base_name, desc, extra=None):
        f = f"{OUT}/{name}.csv"
        df.to_csv(f, index=False)
        c = pd.read_csv(f)
        ck = checks(c)
        ck["U_V_identical_to_" + base_name] = bool(all(np.array_equal(c[v].values, base_df[v].values) for v in ("U", "V")))
        r = {"checks": ck, f"vs_{base_name}": diff(c, base_df), "means": {v: float(c[v].mean()) for v in VARS},
             "sha256_csv": sha256(f), **(extra or {})}
        r["sanity_pass"] = all(v for k, v in ck.items() if k != "n_rows")
        if r["sanity_pass"]:
            zp_ = f"{OUT}/{name}.zip"
            with zipfile.ZipFile(zp_, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
                z.write(f, arcname=f"{name}.csv")
            r["sha256_zip"] = sha256(zp_)
        mabs = r[f"vs_{base_name}"]
        r["desc"] = desc + f"; mean |{name}-{base_name}| " + ", ".join(f"{v} {mabs[v]['mean_abs']:.4f}" for v in VARS)
        open(f"{OUT}/{name}.txt", "w").write(f"{name}: {r['desc']} | sanity {r['sanity_pass']} | csv sha256 "
                                             f"{r['sha256_csv']} | zip sha256 {r.get('sha256_zip')}\n")
        os.remove(f)
        zips[name] = r
        rep["zips"] = zips
        dump()
        log(name, "sanity", ck, "zip", r.get("sha256_zip"))

    Cr_rhw = Cr26.copy()
    for v in range(4):
        Cr_rhw[:, v, :] = Cr26[:, 0, :]
    for cand in cands:
        Z = ZNa if "a" in cand else ZN
        P = P26 if "a" not in cand else T83B.rebuild(M, Z, Cr26, H0n, Pp, R, hours)[0]
        if "c" in cand:
            P = K.apply_li(P, LI, m03, a.li_w)
        if "b" in cand:
            Tr = R.assemble_coef([M["SLOT"], Z, M["LGBR"], Pp], Cr_rhw, H0n, ts)[..., 1]
            if "c" in cand:
                Tr = K.apply_li_T(Tr, LI, m03, a.li_w)
            dT = Tr - P[..., 1]
            rep.setdefault("T_RHw_minus_T", {})[cand] = {"mean": float(dT.mean()), "mean_abs": float(np.abs(dT).mean())}
            P = K.vp_factor(P, Tr, a.kappa)
        assert np.array_equal(P[..., 2:], P26[..., 2:]), cand
        c, _ = to_df(P)
        desc = "; ".join(DESC[x].format(g=a.gamma, k=a.kappa, w=a.li_w) for x in cand) + " (T89)"
        emit(f"C28{cand}", c, c26, "C26", f"C26 + {desc}; U and V as C26")
        sm, clip = shifted(c, lam_m2)
        emit(f"C28{cand}m2", sm, c26m2, "C26m2",
             f"C26m2 + {desc} (C28{cand} + the C26m2 shift: RH -0.2534 D_RH at 03-21 UTC, V +0.1102 D_V; RH clipped); "
             f"U and V as C26m2", {"RH_clip": clip})
        del P, c, sm
    rep["all_sanity_pass"] = all(r["sanity_pass"] for r in zips.values())
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("DONE", rep["minutes"], "min; all sanity", rep["all_sanity_pass"])
    assert rep["all_sanity_pass"]


if __name__ == "__main__":
    main()
