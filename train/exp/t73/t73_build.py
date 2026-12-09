"""T73 build (private Kaggle CPU kernel bh-t73-build; odd/tasks/model-iteration.md T73, S36; rules in
train/exp/t73/PREREG.md): C23_<V>dm for every variant that passed the bh-t73-eval rule.  Never submits.

Inputs (private kernel outputs attached as sources, sha256-checked as in train/exp/t71/t71_build.py, whose helpers and
constants are imported): bh-t62-build (C19.zip, t62_members.npz), bh-t52-da (3 full-data Da seeds), bh-t66-build v2
(C20dm.zip, t66_zoo.npz), bh-t73-full (3 full-data seeds T73<V>_full_s{0,1,2} of each passing variant).
1. C19 rebuilt from the members; csv sha256 must equal C19.zip's csv.
2. C20dm rebuilt (zoo slot ZN, gate, C19m shift); C20d and C20dm csv sha256 must equal T66's.
3. ENS = 2 SLOT - DA3 (float64), X = np.mean of the variant's 3 full-data seeds, and per configuration
     i: SLOT' = (ENS + DA3 + X) / 3     ii: SLOT' = 0.5 X + 0.5 DA3     nf: SLOT' = 0.5 ENS + 0.5 X     (float32)
   C23_<V>dm = step 2 with SLOT' (gate on ZN - SLOT', C19m shift with D from the C19 members kept).
4. Sanity checks (columns, ids, rows = sample_submission.csv, finite, RH in [0, 100]), csv/zip sha256, mean |diff| vs
   C20dm.  Files: C23_<V>dm.zip, C23_<V>dm.txt, t73_build.json.
--self-test: X := the neutral member (SLOT for i, ENS for ii, DA3 for nf), so C23_<V>dm must equal C20dm
(max |diff| <= 0.0011); no bh-t73-full input is needed.

  python train/exp/t73/t73_build.py --out /kaggle/working/out --build S64:ii,DaNF:nf [--self-test]
"""
import argparse, json, os, sys, time, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "t71"), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "..", "nb")]
import numpy as np
from t71_build import (build_c19, sha256, one, C19_ZIP_SHA, C19_CSV_SHA, MEMBERS_SHA, C20DM_ZIP_SHA, C20DM_CSV_SHA,
                       C20D_CSV_SHA, ZOO66_SHA, LAM)

SEEDS = (0, 1, 2)
VARIANTS = ("S64", "S96", "S6", "DaNF")
CFG_DESC = {"i": "U-Net slot = equal thirds of ens20, Da3 and {V}3",
            "ii": "U-Net slot = 0.5 {V}3 + 0.5 Da3 ({V} replaces ens20)",
            "nf": "U-Net slot = 0.5 ens20 + 0.5 {V}3 ({V} replaces Da3)"}
NET_DESC = {"S64": "norm-free S net (W64, dilations 1,2,4,1)", "S96": "norm-free S net (W96, dilations 1,2,4,1)",
            "S6": "norm-free S net (W64, dilations 1,2,4,8,2,1)",
            "DaNF": "Da with every GroupNorm replaced by identity (dualnet_nf --single-head)"}


def parse_builds(s):
    out = []
    for item in s.split(","):
        v, c = item.split(":")
        assert v in VARIANTS and c in (("nf",) if v == "DaNF" else ("i", "ii")), item
        out.append((v, c))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--build", required=True, help="comma list V:cfg from bh-t73-eval's t73_eval_choice.json")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    builds = parse_builds(a.build)
    t0 = time.time()
    OUT = os.path.abspath(a.out)
    os.makedirs(OUT, exist_ok=True)
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    import pandas as pd
    from common import VARS, hours, find, write_submission
    import bh_repro as R
    sfx = "_selftest" if a.self_test else ""
    tag = "t73_build" + sfx
    rep = {"builds": builds, "self_test": a.self_test, "lam_C19m": LAM}
    dump = lambda: json.dump(rep, open(f"{OUT}/{tag}.json", "w"), indent=1, default=float)

    zp, mp, zdm, z66 = one("C19.zip"), one("t62_members.npz"), one("C20dm.zip"), one("t66_zoo.npz")
    assert zp and sha256(zp) == C19_ZIP_SHA, f"C19.zip missing or wrong: {zp}"
    assert mp and sha256(mp) == MEMBERS_SHA, f"t62_members.npz missing or wrong: {mp}"
    assert zdm and sha256(zdm) == C20DM_ZIP_SHA, f"C20dm.zip missing or wrong (bh-t66-build v2?): {zdm}"
    assert z66 and sha256(z66) == ZOO66_SHA, f"t66_zoo.npz missing or wrong (bh-t66-build v2?): {z66}"
    rep["inputs"] = {"C19_zip": zp, "members": mp, "C20dm_zip": zdm, "t66_zoo": z66, "da": {}, "runs": {}}
    da_files = [one(f"T52Da_full_s{s}_test_scored.npy") for s in SEEDS]
    assert all(da_files), da_files
    for s, f in zip(SEEDS, da_files):
        j = json.load(open(f.replace("_test_scored.npy", ".json")))
        assert j["args"]["split"] == "full" and j["args"]["single_head"] and j["args"]["seed"] == s, j["args"]
        rep["inputs"]["da"][f"s{s}"] = {"file": f, "sha256": sha256(f)}
    run_files = {}
    if not a.self_test:
        for v, _ in builds:
            run_files[v] = []
            for s in SEEDS:
                f = one(f"T73{v}_full_s{s}_test_scored.npy")
                assert f, f"missing full-data run T73{v}_full_s{s}"
                j = json.load(open(f.replace("_test_scored.npy", ".json")))
                g = j["args"]
                assert g["split"] == "full" and g["seed"] == s and g["epochs"] == 40, (f, g)
                assert (j.get("norm") == "identity" and g.get("single_head")) if v == "DaNF" else \
                    (j.get("norm_layers") == 0 and j.get("test_finite")), (f, j.get("norm"), j.get("norm_layers"))
                rep["inputs"]["runs"][f"{v}_s{s}"] = {"file": f, "sha256": sha256(f), "args": g}
                run_files[v].append(f)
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

    # ---- 2. C20dm rebuild (as t71_build: C20d + the C19m shift with D from the C19 members)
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
        """train/exp/t66/t66_build.shifted (as t71_build): base + lam_v D_v, rounded to 3 decimals, RH clipped."""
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

    # ---- 3. ENS and DA3
    seeds = [np.load(f).astype(np.float32) for f in da_files]
    for x in seeds:
        assert x.shape == M["SLOT"].shape and np.isfinite(x).all(), x.shape
    DA3 = np.mean(seeds, axis=0)
    ENS = 2.0 * M["SLOT"].astype(np.float64) - DA3.astype(np.float64)
    resid = np.abs((0.5 * ENS + 0.5 * DA3).astype(np.float32) - M["SLOT"]).max()
    rep["ens_recovery"] = {"max_abs_slot_residual": float(resid)}
    assert np.isfinite(ENS).all() and resid < 1e-3, rep["ens_recovery"]
    del seeds
    hsc = hours(ts)
    zips = {}

    def emit(name, f, desc, extra=None):
        c = pd.read_csv(f)
        ck = checks(c)
        r = {"checks": ck, "sanity_pass": all(x for k, x in ck.items() if k != "n_rows"), "sha256_csv": sha256(f),
             "means": {v: float(c[v].mean()) for v in VARS}, "vs_C20dm": diff(c, c20dm), "vs_C19": diff(c, c19),
             **(extra or {})}
        if r["sanity_pass"]:
            zp_ = f"{OUT}/{name}.zip"
            with zipfile.ZipFile(zp_, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
                z.write(f, arcname=f"{name}.csv")
            r["sha256_zip"] = sha256(zp_)
        mabs = r["vs_C20dm"]
        r["desc"] = desc + f"; mean |{name} - C20dm| " + ", ".join(f"{v} {mabs[v]['mean_abs']:.4f}" for v in VARS)
        open(f"{OUT}/{name}.txt", "w").write(f"{name}: {r['desc']} | sanity {r['sanity_pass']} | csv sha256 "
                                             f"{r['sha256_csv']} | zip sha256 {r.get('sha256_zip')}\n")
        os.remove(f)
        zips[name] = r
        log(name, "sanity", r["sanity_pass"], "zip", r.get("sha256_zip"), json.dumps(mabs))

    # ---- 4. one candidate per passing variant
    for v, cfg in builds:
        if a.self_test:
            X = {"i": M["SLOT"].astype(np.float64), "ii": ENS, "nf": DA3.astype(np.float64)}[cfg]
            dd = None
        else:
            dd = [np.load(f).astype(np.float32) for f in run_files[v]]
            for x in dd:
                assert x.shape == M["SLOT"].shape and np.isfinite(x).all(), x.shape
            X = np.mean(dd, axis=0).astype(np.float64)
        if cfg == "i":
            SLOTn = ((ENS + DA3.astype(np.float64) + X) / 3.0).astype(np.float32)
        elif cfg == "ii":
            SLOTn = (0.5 * X + 0.5 * DA3.astype(np.float64)).astype(np.float32)
        else:
            SLOTn = (0.5 * ENS + 0.5 * X).astype(np.float32)
        info = {"config": cfg, "X_minus_DA3_mean_abs": np.abs(X - DA3).mean((0, 1, 2)).tolist(),
                "X_minus_ENS_mean_abs": np.abs(X - ENS).mean((0, 1, 2)).tolist(),
                "X_minus_DA3_mean_abs_00UTC": np.abs(X - DA3)[hsc == 0].mean((0, 1, 2)).tolist(),
                "SLOTn_minus_SLOT_mean_abs": np.abs(SLOTn - M["SLOT"]).mean((0, 1, 2)).tolist()}
        if dd is not None:
            info["seed_pairwise_mean_abs"] = [np.abs(dd[i] - dd[j]).mean((0, 1, 2)).tolist()
                                              for i, j in ((0, 1), (0, 2), (1, 2))]
        rep.setdefault("slots", {})[v] = info
        log(v, cfg, "slot:", json.dumps(info))
        name = f"C23_{v}dm" + (f"{sfx}_{cfg}" if a.self_test else "")
        fm, clip, _ = dm_of(SLOTn, name)
        emit(name, fm, f"C20dm with the {CFG_DESC[cfg].format(V=v)}; {v} = {NET_DESC[v]}, 3 full-data seeds; dry zoo "
                       f"member add_tau10 and the C19m shift (lambda RH -0.2534, V +0.1102, D from the C19 members) "
                       f"kept; RH clipped {clip} values", {"RH_clip": clip, "config": cfg})
        del SLOTn, X, dd
        dump()
    rep["zips"] = zips
    rep["all_sanity_pass"] = all(r["sanity_pass"] for r in zips.values())
    if a.self_test:
        mx = max(r["vs_C20dm"][v]["max_abs"] for r in zips.values() for v in VARS)
        rep["self_test_max_abs"] = mx
        rep["self_test_pass"] = bool(mx <= 0.0011 and rep["all_sanity_pass"])
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    ok = rep["all_sanity_pass"] and rep.get("self_test_pass", True)
    log("DONE", rep["minutes"], "min; pass", ok)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
