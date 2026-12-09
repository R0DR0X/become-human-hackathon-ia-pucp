"""T71 build (private Kaggle CPU kernel bh-t71-build; odd/tasks/model-iteration.md T71, S35; rules in
train/exp/t71/PREREG.md): C22 and C22dm.  Never submits (the parent submits).

Inputs (private kernel outputs attached as sources, all sha256-checked):
  bh-t62-build  C19.zip, t62_members.npz (scored-row SLOT, ZOOA1, ZOO5, LGBR, AR, H0, tte, coef, d_test)
  bh-t52-da     the 3 full-data Da seeds T52Da_full_s{0,1,2}
  bh-t66-build  (v2, config add_tau10) C20dm.zip and t66_zoo.npz (ZN = the C20d zoo slot, scored rows)
  bh-t71-d      the 3 full-data D seeds T71D_full_s{0,1,2} (t46/dualnet.py default mode)
1. C19 rebuilt from the members (build_c19 = train/exp/t63/t63_build.rebuild_c19 with the slot as an argument, as
   train/exp/t67/t67_build.py); csv sha256 must equal C19.zip's csv.
2. C20dm rebuilt: zoo slot ZOOA1 -> ZN, the same assembly + gate (C20d, csv sha256 = bh-t66-build's), then the C19m shift
   (lambda RH -0.2534, V +0.1102; D_v = test-period mean of ZOOA1 - SLOT of the C19 members per scored hour x pixel)
   with train/exp/t66/t66_build.shifted (3-decimal rounding, RH clipped); csv sha256 must equal C20dm.zip's csv.
3. ENS = 2 SLOT - DA3 (float64, as T67), DA3 = np.mean of the 3 Da seeds.  X = np.mean of the 3 Da + 3 D seeds for
   --choice a (mean(Da3, D3)), np.mean of the 3 D seeds for --choice b (D3).  SLOT' = 0.5 ENS + 0.5 X (float32).
   C22   = step 1 with SLOT' (the gate acts on ZOOA1 - SLOT').
   C22dm = step 2 with SLOT' (dry zoo slot ZN and the C19m shift kept; gate on ZN - SLOT').
4. Sanity checks (columns, ids, rows = sample_submission.csv, finite, no NaN, RH in [0, 100]), csv/zip sha256, mean |diff|
   vs C19 / C20dm.  Files: C22.zip (C22.csv), C22dm.zip (C22dm.csv), C22.txt, C22dm.txt, t71_build.json.
--self-test: the D runs := copies of DA3, so C22 must equal C19 and C22dm must equal C20dm (max |diff| <= 0.0011).

  python train/exp/t71/t71_build.py --out /kaggle/working/out --choice a|b [--self-test]
"""
import argparse, glob, hashlib, json, os, sys, time, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "..", "nb")]

C19_ZIP_SHA = "9852fa6e7d7ce705e134c75bc7bb30bff15b0a6ad57cac500f85fbfcc64c0734"
C19_CSV_SHA = "b84a3320d86f3f45b5cf83353360bdc8c0cfeada3c29406947a14882b46c96f5"
MEMBERS_SHA = "4460ea4058f3e397c15ea26015a00e397bebbabe628c2dabec88a029368df9be"
C20DM_ZIP_SHA = "b917e806674ab5be5c55331f9d5dee2da24be43185690ff2f442141728b94b96"
C20DM_CSV_SHA = "fa50f3cb2fc5371bdb8faca76835d56ab55b7d126b1f638ad9ec0a2337f8c4f5"
C20D_CSV_SHA = "16bc87623115fe60e0341837fe30f72a5f5564040c405da514e4cab3e9e04b42"
ZOO66_SHA = "fa618eeea952076c2f2d29fc5ae74ec1e4598eec2c3be0d11aea7f8e13891b2e"
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])          # t62_build.W_R19
KAPPA, D0 = 0.12, 1.5                               # t62_build gate
GATE_VARS = (2, 3)
SEEDS = (0, 1, 2)
LAM = {"RH": -0.2534, "T": 0.0, "U": 0.0, "V": 0.1102}   # C19m (T63, L110)
CHOICE_DESC = {"a": "mean(Da3, D3) = equal-weight mean of the 3 full-data Da seeds and the 3 full-data D seeds",
               "b": "D3 = equal-weight mean of the 3 full-data D seeds"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def one(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    return hits[0] if hits else None


def rollout_coef(coef, wv):
    """Copy of train/exp/t62/t62_build.rollout_coef."""
    alpha = coef[0, :, 3]
    Cr = np.zeros((8, 4, 5))
    for v in range(4):
        Cr[:, v, :3] = (1 - wv[v]) * coef[:, v, :3]
        Cr[1:, v, 3] = wv[v]
        Cr[0, v, 3] = wv[v] * (1 - alpha[v])
        Cr[:, v, 4] = coef[:, v, 3]
    assert np.allclose(Cr[1:, :, :4].sum(2), 1) and np.allclose(Cr[0].sum(1), 1)
    return Cr


def build_c19(M, SLOT, ZA, R, hours):
    """train/exp/t63/t63_build.rebuild_c19 with the U-Net slot and the zoo slot as arguments (copy of t67_build)."""
    tte = M["tte"]
    sc = hours(tte) % 3 == 0
    ts = tte[sc]
    hs = hours(ts)
    coef = M["coef"]
    alpha = coef[0, :, 3]
    LGBR, AR = M["LGBR"], M["AR"]
    Cr19 = rollout_coef(coef, W_R19)
    P = R.assemble_coef([SLOT, ZA, LGBR, AR], Cr19, M["H0"], ts)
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
            w0 = Cr19[b, v, 0] / (1 - alpha[v]) if b == 0 else Cr19[b, v, 0]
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
    ap.add_argument("--choice", required=True, choices=["a", "b"], help="the PREREG choice of bh-t71-eval")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    OUT = os.path.abspath(a.out)
    os.makedirs(OUT, exist_ok=True)
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    import pandas as pd
    from common import VARS, hours, find, write_submission
    import bh_repro as R
    tag = "t71_build" + (f"_selftest_{a.choice}" if a.self_test else "")
    sfx = f"_selftest_{a.choice}" if a.self_test else ""
    rep = {"choice": a.choice, "slot_member": CHOICE_DESC[a.choice], "self_test": a.self_test, "lam_C19m": LAM}
    dump = lambda: json.dump(rep, open(f"{OUT}/{tag}.json", "w"), indent=1, default=float)

    # ---- inputs, all checked before any work
    zp, mp, zdm, z66 = one("C19.zip"), one("t62_members.npz"), one("C20dm.zip"), one("t66_zoo.npz")
    assert zp and sha256(zp) == C19_ZIP_SHA, f"C19.zip missing or wrong: {zp}"
    assert mp and sha256(mp) == MEMBERS_SHA, f"t62_members.npz missing or wrong: {mp}"
    assert zdm and sha256(zdm) == C20DM_ZIP_SHA, f"C20dm.zip missing or wrong (bh-t66-build v2?): {zdm}"
    assert z66 and sha256(z66) == ZOO66_SHA, f"t66_zoo.npz missing or wrong (bh-t66-build v2?): {z66}"
    rep["inputs"] = {"C19_zip": zp, "members": mp, "C20dm_zip": zdm, "t66_zoo": z66, "da": {}, "d": {}}
    da_files = [one(f"T52Da_full_s{s}_test_scored.npy") for s in SEEDS]
    assert all(da_files), da_files
    for s, f in zip(SEEDS, da_files):
        j = json.load(open(f.replace("_test_scored.npy", ".json")))
        assert j["args"]["split"] == "full" and j["args"]["single_head"] and j["args"]["seed"] == s, j["args"]
        rep["inputs"]["da"][f"s{s}"] = {"file": f, "sha256": sha256(f)}
    d_files = []
    if not a.self_test:
        for s in SEEDS:
            f = one(f"T71D_full_s{s}_test_scored.npy")
            assert f, f"missing full-data D run T71D_full_s{s}"
            j = json.load(open(f.replace("_test_scored.npy", ".json")))
            assert (j["args"]["split"] == "full" and not j["args"].get("single_head") and not j["args"].get("keep_hours")
                    and j["args"]["seed"] == s and j["args"]["width"] == 64 and j["args"]["lags"] == "-2,-1,0,1,2"
                    and j["args"]["epochs"] == 40 and j.get("loss_hours") is None), (f, j["args"])
            rep["inputs"]["d"][f"s{s}"] = {"file": f, "sha256": sha256(f), "head_hours": j.get("head_of_hour")}
            d_files.append(f)
    M = dict(np.load(mp))
    Z66 = np.load(z66)
    ZN = Z66["ZN"]
    sample = pd.read_csv(find("sample_submission.csv"))

    def read_zip(p, name):
        with zipfile.ZipFile(p) as z:
            assert z.namelist() == [name], z.namelist()
            with z.open(name) as fh:
                c = pd.read_csv(fh)
        assert list(c.columns) == list(sample.columns) and (c["id"].values == sample["id"].values).all()
        return c

    c19, c20dm = read_zip(zp, "C19.csv"), read_zip(zdm, "C20dm.csv")
    log("inputs ok", {k: v.shape for k, v in M.items()}, "ZN", ZN.shape, "D runs", len(d_files))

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

    def csv_of(P, ts, name):
        f = f"{OUT}/{name}.csv"
        write_submission(P, ts, f)
        return f

    # ---- 1. C19 rebuild
    P19, ts = build_c19(M, M["SLOT"], M["ZOOA1"], R, hours)
    assert (Z66["tte_scored"] == ts).all() and ZN.shape == M["ZOOA1"].shape
    f = csv_of(P19, ts, "C19_rebuilt")
    rb = pd.read_csv(f)
    rep["C19_rebuild"] = {"csv_sha256": sha256(f), "equals_zip_csv": sha256(f) == C19_CSV_SHA,
                          "max_abs_vs_zip": {v: float(np.abs(rb[v].values - c19[v].values).max()) for v in VARS}}
    os.remove(f)
    del rb, P19
    log("C19 rebuild:", json.dumps(rep["C19_rebuild"]))
    assert rep["C19_rebuild"]["equals_zip_csv"], rep["C19_rebuild"]
    dump()

    # ---- 2. C20dm rebuild (C20d + the C19m shift with D from the C19 members)
    hs = hours(ts)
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
        """Copy of train/exp/t66/t66_build.shifted (t63_build emit): base + lam_v D_v, rounded, RH clipped."""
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

    def dm_of(SLOT, name):
        """C20d-type assembly (zoo slot ZN) with SLOT, then the C19m shift; returns (csv path, clip, C20d-type sha)."""
        P, ts2 = build_c19(M, SLOT, ZN, R, hours)
        assert (ts2 == ts).all()
        fd = csv_of(P, ts, name + "_noshift")
        del P
        sd = sha256(fd)
        sub, clip = shifted(pd.read_csv(fd))
        os.remove(fd)
        fm = f"{OUT}/{name}.csv"
        sub.to_csv(fm, index=False)
        return fm, clip, sd

    f, clip20, sd = dm_of(M["SLOT"], "C20dm_rebuilt")
    rb = pd.read_csv(f)
    rep["C20dm_rebuild"] = {"csv_sha256": sha256(f), "equals_zip_csv": sha256(f) == C20DM_CSV_SHA,
                            "C20d_csv_sha256": sd, "C20d_equals_t66": sd == C20D_CSV_SHA, "RH_clip": clip20,
                            "max_abs_vs_zip": {v: float(np.abs(rb[v].values - c20dm[v].values).max()) for v in VARS}}
    os.remove(f)
    del rb
    log("C20dm rebuild:", json.dumps(rep["C20dm_rebuild"]))
    assert rep["C20dm_rebuild"]["equals_zip_csv"] and rep["C20dm_rebuild"]["C20d_equals_t66"], rep["C20dm_rebuild"]
    dump()

    # ---- 3. the new slot
    seeds = [np.load(f).astype(np.float32) for f in da_files]
    for x in seeds:
        assert x.shape == M["SLOT"].shape and np.isfinite(x).all(), x.shape
    DA3 = np.mean(seeds, axis=0)                                        # as t62_build
    ENS = 2.0 * M["SLOT"].astype(np.float64) - DA3.astype(np.float64)
    resid = np.abs((0.5 * ENS + 0.5 * DA3).astype(np.float32) - M["SLOT"]).max()
    rep["ens_recovery"] = {"max_abs_slot_residual": float(resid)}
    assert np.isfinite(ENS).all() and resid < 1e-3, rep["ens_recovery"]
    dd = [DA3.copy() for _ in SEEDS] if a.self_test else [np.load(f).astype(np.float32) for f in d_files]
    for x in dd:
        assert x.shape == M["SLOT"].shape and np.isfinite(x).all(), x.shape
    D3 = np.mean(dd, axis=0)
    X = np.mean(seeds + dd, axis=0) if a.choice == "a" else D3
    SLOTn = (0.5 * ENS + 0.5 * X).astype(np.float32)
    hsc = hours(ts)
    rep["slot"] = {"D3_minus_DA3_mean_abs": np.abs(D3 - DA3).mean((0, 1, 2)).tolist(),
                   "D3_minus_DA3_mean": (D3 - DA3).mean((0, 1, 2)).tolist(),
                   "D3_minus_DA3_mean_abs_00UTC": np.abs(D3 - DA3)[hsc == 0].mean((0, 1, 2)).tolist(),
                   "X_minus_DA3_mean_abs": np.abs(X - DA3).mean((0, 1, 2)).tolist(),
                   "SLOTn_minus_SLOT_mean_abs": np.abs(SLOTn - M["SLOT"]).mean((0, 1, 2)).tolist(),
                   "D_seed_pairwise_mean_abs": [np.abs(dd[i] - dd[j]).mean((0, 1, 2)).tolist()
                                                for i, j in ((0, 1), (0, 2), (1, 2))]}
    del seeds, dd, D3, X, ENS
    log("slot:", json.dumps(rep["slot"]))
    dump()

    zips = {}

    def emit(name, f, desc, extra=None):
        c = pd.read_csv(f)
        ck = checks(c)
        r = {"checks": ck, "sanity_pass": all(v for k, v in ck.items() if k != "n_rows"), "sha256_csv": sha256(f),
             "means": {v: float(c[v].mean()) for v in VARS}, "vs_C19": diff(c, c19), "vs_C20dm": diff(c, c20dm),
             **(extra or {})}
        if r["sanity_pass"]:
            zp_ = f"{OUT}/{name}.zip"
            with zipfile.ZipFile(zp_, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
                z.write(f, arcname=f"{name}.csv")
            r["sha256_zip"] = sha256(zp_)
        ref = "C20dm" if name.startswith("C22dm") else "C19"
        mabs = r[f"vs_{ref}"]
        r["desc"] = desc + f"; mean |{name} - {ref}| " + ", ".join(f"{v} {mabs[v]['mean_abs']:.4f}" for v in VARS)
        open(f"{OUT}/{name}.txt", "w").write(f"{name}: {r['desc']} | sanity {r['sanity_pass']} | csv sha256 "
                                             f"{r['sha256_csv']} | zip sha256 {r.get('sha256_zip')}\n")
        os.remove(f)
        zips[name] = r
        log(name, "sanity", r["sanity_pass"], "zip", r.get("sha256_zip"), json.dumps(mabs))
        return r

    # ---- 4. C22 and C22dm
    P22, _ = build_c19(M, SLOTn, M["ZOOA1"], R, hours)
    f22 = csv_of(P22, ts, "C22" + sfx)
    del P22
    emit("C22" + sfx, f22, f"C19 with the Da half of the U-Net slot = {CHOICE_DESC[a.choice]} (T71 choice ({a.choice}); "
                           "D = t46/dualnet.py default: 7 hour heads, 00/01 UTC out of the loss); everything else as C19")
    f22m, clip22, _ = dm_of(SLOTn, "C22dm" + sfx)
    emit("C22dm" + sfx, f22m, f"C20dm with the Da half of the U-Net slot = {CHOICE_DESC[a.choice]} (T71 choice "
                              f"({a.choice})); dry zoo member add_tau10 and the C19m shift (lambda RH -0.2534, V +0.1102, "
                              f"D from the C19 members) kept; RH clipped {clip22} values", {"RH_clip": clip22})
    rep["zips"] = zips
    rep["all_sanity_pass"] = all(r["sanity_pass"] for r in zips.values())
    if a.self_test:
        mx = max(max(zips["C22" + sfx]["vs_C19"][v]["max_abs"] for v in VARS),
                 max(zips["C22dm" + sfx]["vs_C20dm"][v]["max_abs"] for v in VARS))
        rep["self_test_max_abs"] = mx
        rep["self_test_pass"] = bool(mx <= 0.0011 and rep["all_sanity_pass"])
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    ok = rep["all_sanity_pass"] and rep.get("self_test_pass", True)
    log("DONE", rep["minutes"], "min; pass", ok)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
