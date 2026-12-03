"""T92 build (private Kaggle CPU kernel bh-t92-build; odd/tasks/model-iteration.md T92, S41/S42; PREREG.md).  Never
submits.  Only run if UL passed bh-t92-eval.  Copy of train/exp/t90/t90_build.py (not edited) with a T92 step 4.

Inputs (private kernel outputs attached as sources, sha256-checked before any work):
  bh-t62-build : C19.zip, t62_members.npz (scored-row C19 members SLOT = 0.5 ens20 + 0.5 Da3, ZOOA1, LGBR, AR, H0, ...)
  bh-t66-build : t66_zoo.npz (ZN = the C20d zoo slot, add_tau10)
  bh-t52-da    : T52Da_full_s{0,1,2}_test_scored.npy (the 3 full-data Da seeds of C18a ... C26)
  bh-t90-full  : T90L1_full_s{0,1,2}_test_scored.npy (the 3 full-data L1->MSE Da seeds of C28l; sha256 of bh-t90-build)
  bh-t92-full  : T92UL_full_s{0..5}_test.npy (the 6 full-data L1->MSE W64 U-Nets; all test hours, scored rows taken)
Steps:
  1. C20d rebuilt (csv sha256 16bc8762...).
  2. C26 / C26m2 rebuilt as in t90_build.py (csv sha256 3ef9a888... / f806af19...).
  3. C28l / C28lm2 rebuilt as in t90_build.py --items L1:item: DA3 = mean of the T52 Da seeds, ENS = 2 SLOT - DA3,
     DAL = mean of the 3 T90 L1 seeds, SLOT28 = 0.5 ENS + 0.5 DAL; csv sha256 must equal 53b205f4... / 04e32fd8...
  4. UL6 = mean of the 6 T92 UL seeds (scored test rows), with its U/V set to ENS when take_UV is false (--uv base);
     ENSu = 0.5 ENS + 0.5 UL6; SLOTu = 0.5 ENSu + 0.5 DAL.  C29u = C28l with SLOTu (same 00 UTC RH model, alpha,
     rollout and coefficients; the gate acts on the new slot); C29um2 = C29u + the C26m2 shift (RH -0.2534 D_RH at
     03-21 UTC, V +0.1102 D_V; D from the C19 members).
  5. Sanity checks (columns, ids, rows, finite, no NaN, RH in [0, 100]), csv / zip sha256, mean |diff| vs C28l / C28lm2.
--self-test: UL6 := ENS (no T92 runs needed), so ENSu = ENS and C29u must equal C28l, C29um2 must equal C28lm2
(max |diff| <= 0.0011; in practice 0).

  python train/exp/t92/t92_build.py --out DIR --uv item|base [--self-test]
"""
import argparse, glob, hashlib, json, os, sys, time, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "t83"), os.path.join(HERE, "..", "t66"), os.path.join(HERE, "..", "t63"),
                os.path.join(HERE, "..", "t29"), os.path.join(HERE, "..", "t58"), os.path.join(HERE, "..", "t25"),
                os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "..", "nb")]
from t92_runs import FULL_SEEDS, CAND, run_name, args_ok

C19_ZIP_SHA = "9852fa6e7d7ce705e134c75bc7bb30bff15b0a6ad57cac500f85fbfcc64c0734"
MEMBERS_SHA = "4460ea4058f3e397c15ea26015a00e397bebbabe628c2dabec88a029368df9be"
ZOO_SHA = "fa618eeea952076c2f2d29fc5ae74ec1e4598eec2c3be0d11aea7f8e13891b2e"         # bh-t66-build add_tau10 t66_zoo.npz
C20D_CSV_SHA = "16bc87623115fe60e0341837fe30f72a5f5564040c405da514e4cab3e9e04b42"
C26_CSV_SHA = "3ef9a8888a661ff2e59cbd9d6ef0ee6c91b54f5f62737451f700373888148709"     # bh-t83-build C26
C26M2_CSV_SHA = "f806af19b27efc9fd1d15418e94df292a8e3e656dc961114d5a209dd1021a6e0"   # bh-t83-build C26m2
C28L_CSV_SHA = "53b205f4c420998fb499ab33012d86ad01294e51efdd44e7cb5a9692fe513b68"    # bh-t90-build C28l
C28LM2_CSV_SHA = "04e32fd8b4d43a591e23178bc5e612495461e2f3cddf8cee8b6fbee125c32f87"  # bh-t90-build C28lm2
L1_SHA = {0: "908f99504220cae547b0eaf91a28609bb1f42320d8da536f2c97febfca63f96f",      # bh-t90-full (bh-t90-build json)
          1: "e8bb812f18c10bdec0fab9549340e348cf6ee2d66547d0c5c1aebabae31370d1",
          2: "d006ca1e1d0d5893f604ad4ca22311dd45e2468e7bbec37a77a0d8df8f894e79"}
ALPHA_RH = 0.7049391116252829                                                      # bh-t83-val alpha_build
LAM_PUB = {"RH": -0.2534, "T": 0.0, "U": 0.0, "V": 0.1102}                          # C19m (L110)
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])
DA_SEEDS = (0, 1, 2)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def one(pattern, sha=None):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    if sha is not None:
        hits = [h for h in hits if sha256(h) == sha]
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--uv", required=True, choices=["item", "base"], help="bh-t92-eval build_uv")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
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
    import zoo
    import h00 as H
    import t58_lib as T58
    import t54_lib as A
    tag = "t92_build" + ("_selftest" if a.self_test else "")
    rep = {"uv": a.uv, "self_test": a.self_test, "alpha_rh": ALPHA_RH, "lam_public": LAM_PUB}
    dump = lambda: json.dump(rep, open(f"{OUT}/{tag}.json", "w"), indent=1, default=float)

    # ---- inputs, all checked before any work
    zp, mp, zz = one("C19.zip", C19_ZIP_SHA), one("t62_members.npz", MEMBERS_SHA), one("t66_zoo.npz", ZOO_SHA)
    for k, v in {"C19.zip": zp, "t62_members.npz": mp, "t66_zoo.npz": zz}.items():
        assert v, f"{k} missing or wrong sha256"
    da_files = [one(f"T52Da_full_s{s}_test_scored.npy") for s in DA_SEEDS]
    assert all(da_files), da_files
    l1_files = [one(f"T90L1_full_s{s}_test_scored.npy", L1_SHA[s]) for s in DA_SEEDS]
    assert all(l1_files), ("T90 L1 full seeds missing or wrong sha256", l1_files)
    rep["inputs"] = {"C19_zip": zp, "members": mp, "t66_zoo": zz, "da": {}, "t90_l1": {}, "t92": {}}
    for s, f in zip(DA_SEEDS, da_files):
        j = json.load(open(f.replace("_test_scored.npy", ".json")))
        assert j["args"]["split"] == "full" and j["args"]["single_head"] and j["args"]["seed"] == s, j["args"]
        rep["inputs"]["da"][f"s{s}"] = {"file": f, "sha256": sha256(f)}
    for s, f in zip(DA_SEEDS, l1_files):
        j = json.load(open(f.replace("_test_scored.npy", ".json")))
        assert j["args"]["split"] == "full" and j["args"]["l1_epochs"] == 30 and j["args"]["seed"] == s, j["args"]
        rep["inputs"]["t90_l1"][f"s{s}"] = {"file": f, "sha256": L1_SHA[s]}
    ul_files = []
    if not a.self_test:
        for k in FULL_SEEDS:
            n = run_name("UL", "full", k)
            f = one(f"{n}_test.npy")
            assert f, f"missing full-data run {n}"
            j = json.load(open(f.replace("_test.npy", ".json")))
            assert args_ok(j, "UL", "full", k), (n, j["args"])
            rep["inputs"]["t92"][n] = {"file": f, "sha256": sha256(f), "minutes": j.get("minutes"),
                                       "last_loss": j["hist"][-1]["loss"]}
            ul_files.append(f)
    M = dict(np.load(mp))
    Z66 = np.load(zz)
    ZN = Z66["ZN"]
    assert ZN.shape == M["ZOOA1"].shape and str(Z66["config"]) == "add_tau10"
    sample = pd.read_csv(find("sample_submission.csv"))
    dump()

    def checks(c):
        num = c[VARS].to_numpy()
        return {"columns": list(c.columns) == list(sample.columns), "rows": len(c) == len(sample),
                "ids": bool(len(c) == len(sample) and (c["id"].values == sample["id"].values).all()),
                "finite": bool(np.isfinite(num).all()), "no_nan": not c.isna().any().any(),
                "RH_in_0_100": bool(c["RH"].between(0, 100).all()), "n_rows": int(len(c))}

    tte = M["tte"]
    sc_te = hours(tte) % 3 == 0
    ts = tte[sc_te]
    hs = hours(ts)
    pos = {k: i for i, k in enumerate(ts)}
    parts = sample["id"].str.split("_", expand=True)
    ti = parts[0].map(pos).values
    assert not np.isnan(ti.astype(float)).any()
    ti = ti.astype(int)
    hrow = hs[ti]

    def diff(x, y):
        out = {}
        for v in VARS:
            dd = x[v].values - y[v].values
            out[v] = {"max_abs": float(np.abs(dd).max()), "mean_abs": float(np.abs(dd).mean()),
                      "mean_delta": float(dd.mean()), "mean_abs_00": float(np.abs(dd[hrow == 0]).mean()),
                      "mean_abs_03_21": float(np.abs(dd[hrow != 0]).mean())}
        return out

    G = M["ZOOA1"].astype(np.float64) - M["SLOT"].astype(np.float64)            # D from the C19 members (t63 / t83)
    Dm = np.stack([G[hs == hh].mean(0) for hh in range(0, 24, 3)])
    del G
    Drow = Dm[hs[ti] // 3, parts[1].astype(int).values, parts[2].astype(int).values, :]

    def shifted_m2(base_df):
        """t83_build C26m2: base + lam D with RH shifted at 03-21 UTC only, rounded to 3 decimals, RH clipped."""
        lam = {"RH": np.where(hrow == 0, 0.0, LAM_PUB["RH"]), "V": LAM_PUB["V"]}
        sub = pd.DataFrame({"id": sample["id"]})
        clip = 0
        for k, v in enumerate(VARS):
            x = base_df[v].to_numpy(np.float64)
            lv = lam.get(v, 0.0)
            x = x + lv * Drow[:, k] if np.any(lv != 0) else x.copy()
            x = np.round(x, 3)
            if v == "RH":
                clip = int(((x < 0) | (x > 100)).sum())
                x = np.clip(x, 0, 100)
            sub[v] = x
        return sub, clip

    def csv_df(P, name):
        f = f"{OUT}/{name}.csv"
        write_submission(P, ts, f)
        s = sha256(f)
        c = pd.read_csv(f)
        os.remove(f)
        return c, s

    def df_sha(df, name):
        f = f"{OUT}/{name}.csv"
        df.to_csv(f, index=False)
        s = sha256(f)
        c = pd.read_csv(f)
        os.remove(f)
        return c, s

    # ---- 1. C20d rebuild
    Cr19 = T63.rollout_coef(M["coef"], W_R19)
    P20, ts2 = T83B.rebuild(M, ZN, Cr19, M["H0"], M["AR"], R, hours)
    assert (ts2 == ts).all()
    c20, s20 = csv_df(P20, "_c20d")
    del P20, c20
    rep["C20d_rebuild"] = {"csv_sha256": s20, "equals_t66_csv": s20 == C20D_CSV_SHA}
    log("C20d rebuild", json.dumps(rep["C20d_rebuild"]))
    dump()
    assert rep["C20d_rebuild"]["equals_t66_csv"]

    # ---- 2. C26 / C26m2 rebuild (t83_build item 1)
    ta = time.time()
    ctx = zoo.Context()
    d = ctx.d
    assert (ctx.t[ctx.ntr:] == tte).all()
    Xg = ctx.G[:ctx.ntr].reshape(ctx.ntr, 70, 35, 4)
    li = ctx.lag_rows(A.AR_LAGS)
    mdl = R.fit_h00(d)
    mdlp = H.fit_h00(d, gfs_to_wrf(d["Xtr"], d), hours(d["ttr"]) == 0, lam=0.01, rh_phys=True)
    H0p = R.predict_h00(mdlp, d)
    rep["h00"] = {"phys_vs_stored_H0_max_abs": np.abs(H0p - M["H0"]).max((0, 1, 2)).tolist()}
    assert max(rep["h00"]["phys_vs_stored_H0_max_abs"][1:]) < 1e-3, rep["h00"]
    H0n = M["H0"].copy()
    H0n[..., 0] = H0p[..., 0]
    B, out, info = T83.ar_member83(ctx, d, Xg, "full", mdl, li, H, rh_phys=False)
    Pa, _ = T58.ar_fields(B, out, ts, M["ZOO5"])
    Pa[..., 0] = np.clip(Pa[..., 0], 0, 100)
    Bp, outp, infop = T83.ar_member83(ctx, d, Xg, "full", mdlp, li, H, rh_phys=True)
    Pp, _ = T58.ar_fields(Bp, outp, ts, M["ZOO5"])
    Pp[..., 0] = np.clip(Pp[..., 0], 0, 100)
    assert np.isfinite(Pp).all()
    rep["rollout"] = {"rerun_vs_stored_AR_max_abs": np.abs(Pa - M["AR"]).max((0, 1, 2)).tolist(),
                      "lam": [info["lam"], infop["lam"]], "seconds": round(time.time() - ta, 1)}
    log("h00 / rollout", json.dumps({k: rep[k] for k in ("h00", "rollout")}, default=float))
    assert max(rep["rollout"]["rerun_vs_stored_AR_max_abs"]) < 1e-3, rep["rollout"]
    del ctx, Xg, B, out, Bp, outp, Pa
    Cr26 = Cr19.copy()
    a17 = M["coef"][0, 0, 3]
    w = Cr19[0, 0, :4] / (1 - a17)                                             # [SLOT, zoo, LGBr, AR] at 00 UTC
    assert abs(w.sum() - 1) < 1e-9
    w[0] += w[1]
    w[1] = 0.0
    Cr26[0, 0, :4] = (1 - ALPHA_RH) * w
    Cr26[0, 0, 4] = ALPHA_RH
    rep["coef_C26_00UTC_RH"] = Cr26[0, 0].tolist()

    def c26_like(SLOT):
        P, _ = T83B.rebuild({**M, "SLOT": SLOT}, ZN, Cr26, H0n, Pp, R, hours)
        return P

    P26 = c26_like(M["SLOT"])
    c26, s26 = csv_df(P26, "_c26")
    del P26
    c26m2, s26m2 = df_sha(shifted_m2(c26)[0], "_c26m2")
    rep["C26_rebuild"] = {"csv_sha256": s26, "equals_t83_csv": s26 == C26_CSV_SHA}
    rep["C26m2_rebuild"] = {"csv_sha256": s26m2, "equals_t83_csv": s26m2 == C26M2_CSV_SHA}
    log("C26 rebuild", json.dumps(rep["C26_rebuild"]), "C26m2 rebuild", json.dumps(rep["C26m2_rebuild"]))
    dump()
    assert rep["C26_rebuild"]["equals_t83_csv"] and rep["C26m2_rebuild"]["equals_t83_csv"], rep

    # ---- 3. C28l / C28lm2 rebuild (t90_build --items L1:item)
    seeds = [np.load(f).astype(np.float32) for f in da_files]
    for x in seeds:
        assert x.shape == M["SLOT"].shape and np.isfinite(x).all(), x.shape
    DA3 = np.mean(seeds, axis=0)
    ENS = 2.0 * M["SLOT"].astype(np.float64) - DA3.astype(np.float64)
    resid = np.abs((0.5 * ENS + 0.5 * DA3).astype(np.float32) - M["SLOT"]).max()
    rep["ens_recovery"] = {"max_abs_slot_residual": float(resid)}
    assert np.isfinite(ENS).all() and resid < 1e-3, rep["ens_recovery"]
    del seeds
    xs = [np.load(f).astype(np.float32) for f in l1_files]
    for x in xs:
        assert x.shape == M["SLOT"].shape and np.isfinite(x).all(), x.shape
    DAL = np.mean(xs, axis=0)
    del xs
    P28 = c26_like((0.5 * ENS + 0.5 * DAL).astype(np.float32))
    c28x, _ = csv_df(P28, "_c28l")
    del P28
    c28l, s28 = df_sha(c28x, "_c28l")                                          # = t90_build emit (csv re-written)
    c28lm2, s28m2 = df_sha(shifted_m2(c28x)[0], "_c28lm2")                    # t90_build: shift of cx
    rep["C28l_rebuild"] = {"csv_sha256": s28, "equals_t90_csv": s28 == C28L_CSV_SHA}
    rep["C28lm2_rebuild"] = {"csv_sha256": s28m2, "equals_t90_csv": s28m2 == C28LM2_CSV_SHA}
    log("C28l rebuild", json.dumps(rep["C28l_rebuild"]), "C28lm2 rebuild", json.dumps(rep["C28lm2_rebuild"]))
    dump()
    assert rep["C28l_rebuild"]["equals_t90_csv"] and rep["C28lm2_rebuild"]["equals_t90_csv"], rep

    # ---- 4. UL slot and candidates
    zips = {}
    sfx = "_selftest" if a.self_test else ""

    def emit(name, df, refs, desc, extra=None):
        f = f"{OUT}/{name}.csv"
        df.to_csv(f, index=False)
        c = pd.read_csv(f)
        ck = checks(c)
        r = {"checks": ck, "sanity_pass": all(v for k, v in ck.items() if k != "n_rows"), "sha256_csv": sha256(f),
             "means": {v: float(c[v].mean()) for v in VARS}, **{f"vs_{k}": diff(c, x) for k, x in refs.items()},
             **(extra or {})}
        if r["sanity_pass"]:
            zp_ = f"{OUT}/{name}.zip"
            with zipfile.ZipFile(zp_, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
                z.write(f, arcname=f"{name}.csv")
            r["sha256_zip"] = sha256(zp_)
        k0 = next(iter(refs))
        r["desc"] = desc + f"; mean |diff vs {k0}| " + ", ".join(f"{v} {r[f'vs_{k0}'][v]['mean_abs']:.4f}" for v in VARS)
        open(f"{OUT}/{name}.txt", "w").write(f"{name}: {r['desc']} | sanity {r['sanity_pass']} | csv sha256 "
                                             f"{r['sha256_csv']} | zip sha256 {r.get('sha256_zip')}\n")
        os.remove(f)
        zips[name] = r
        rep["zips"] = zips
        dump()
        log(name, "sanity", r["sanity_pass"], "zip", r.get("sha256_zip"))
        return c

    if a.self_test:
        UL6 = ENS.astype(np.float64).copy()
    else:
        us = []
        for f in ul_files:
            x = np.load(f)
            assert x.shape[0] == len(tte), (x.shape, len(tte))
            x = x[sc_te].astype(np.float32)
            assert x.shape == M["SLOT"].shape and np.isfinite(x).all(), x.shape
            us.append(x)
        UL6 = np.mean(us, axis=0)
        del us
    if a.uv == "base":
        UL6[..., 2:] = ENS[..., 2:]
    rep["slot"] = {"uv": a.uv, "UL6_minus_ENS_mean": (UL6 - ENS).mean((0, 1, 2)).tolist(),
                   "UL6_minus_ENS_mean_abs": np.abs(UL6 - ENS).mean((0, 1, 2)).tolist()}
    ENSu = 0.5 * ENS + 0.5 * UL6
    SLOTu = (0.5 * ENSu + 0.5 * DAL).astype(np.float32)
    del UL6, ENSu
    Pu = c26_like(SLOTu)
    cu, _ = csv_df(Pu, "_" + CAND[0])
    del Pu
    desc = ("C28l with the ens20 half of the U-Net slot = 0.5 ens20 + 0.5 mean of 6 full-data L1->MSE W64 U-Nets "
            "(plain F64 member, L1 epochs 1-26, MSE 27-35)"
            + (" for all variables" if a.uv == "item" else " for RH/T, ens20 only for U/V")
            + "; Da half = the 3 T90 L1->MSE Da seeds; everything else as C26 (00 UTC RH rebuild, alpha_RH 0.7049, "
              "gate on the new slot)")
    emit(CAND[0] + sfx, cu, {"C28l": c28l, "C26": c26}, desc)
    sm, clip = shifted_m2(cu)
    emit(CAND[1] + sfx, sm, {"C28lm2": c28lm2, "C26m2": c26m2},
         desc + "; plus the C26m2 public shift (RH -0.2534 D_RH at 03-21 UTC only, V +0.1102 D_V; D from the C19 "
                "members), RH clipped", {"RH_clip": clip})
    ok = all(r["sanity_pass"] for r in zips.values())
    if a.self_test:
        mx = [max(zips[CAND[0] + sfx]["vs_C28l"][v]["max_abs"] for v in VARS),
              max(zips[CAND[1] + sfx]["vs_C28lm2"][v]["max_abs"] for v in VARS)]
        rep["self_test_max_abs"] = mx
        rep["self_test_pass"] = bool(max(mx) <= 0.0011)
        ok = ok and rep["self_test_pass"]
    rep["all_pass"] = ok
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("DONE", rep["minutes"], "min; pass", ok)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
