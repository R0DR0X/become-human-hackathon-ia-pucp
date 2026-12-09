"""T67 build (private Kaggle CPU kernel bh-t67-build; odd/tasks/model-iteration.md T67, S32): C20v and C20v+m.
Never submits (the parent submits).

Inputs (private kernel outputs attached as sources): bh-t62-build (C19.zip and t62_members.npz: the scored-row C19
members SLOT, ZOOA1, ZOO5, LGBR, AR, H0, tte, coef, d_test), bh-t52-da (the 3 full-data Da seeds T52Da_full_s{0,1,2}),
bh-t67-full (full-data variant runs T67<v>_full_s<k>), bh-t63-combo (C19m.zip, for the comparison only).

1. C19 rebuild from the members, exactly as train/exp/t63/t63_build.rebuild_c19 (= train/exp/t62/t62_build.py C19 block:
   assemble_coef with the noU rollout coefficients, then the U/V distance gate), checked against C19.zip (csv sha256).
2. The Da slot widened (PREREG.md): DA3 = np.mean of the 3 T52 Da seeds (as t62_build); ENS = 2 SLOT - DA3 (float64; the
   members store only SLOT = 0.5 ENS + 0.5 DA3, float32); DAv = np.mean of the 3 Da seeds + the 2 full-data seeds of
   every chosen variant (equal weight per run); SLOTv = 0.5 ENS + 0.5 DAv (float32).
   C20v = the C19 assembly + gate with SLOTv in place of SLOT (everything else unchanged).
3. C20v+m = C20v + sum_v lam_v D_v with the C19m shift (lam RH -0.2534, V +0.1102, T = U = 0) and D_v from the C19
   members (test-period mean of ZOOA1 - SLOT per scored hour x pixel, as train/exp/t63/t63_build.py), applied to the
   C20v csv values, rounded to 3 decimals, RH clipped afterwards (t63 emit).
   Files: C20v.zip (C20v.csv) and C20vm.zip (C20vm.csv) = C20v+m.
4. Sanity checks (columns, ids, rows = sample_submission.csv, finite, no NaN, RH in [0, 100]), csv/zip sha256, mean |diff|
   vs C19 (and C20v+m vs C19m).
--self-test: the variant runs are replaced by one copy of the DA3 mean, so C20v must equal C19 up to the 3-decimal
rounding (max |diff| <= 0.0011) and C20v+m must equal C19m the same way.

  python train/exp/t67/t67_build.py --out /kaggle/working/out --variants TH,HD,DO,L1,L4,W96 [--self-test]
"""
import argparse, glob, hashlib, json, os, sys, time, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "..", "nb")]
from t67_variants import VARIANTS, SEEDS, run_name

C19_ZIP_SHA = "9852fa6e7d7ce705e134c75bc7bb30bff15b0a6ad57cac500f85fbfcc64c0734"
C19_CSV_SHA = "b84a3320d86f3f45b5cf83353360bdc8c0cfeada3c29406947a14882b46c96f5"
C19M_ZIP_SHA = "117eb45dac413ea93e5be740fb683dbf418839737771a4d9e279642bc35e1cbc"
MEMBERS_SHA = "4460ea4058f3e397c15ea26015a00e397bebbabe628c2dabec88a029368df9be"
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])          # t62_build.W_R19
KAPPA, D0 = 0.12, 1.5                               # t62_build gate
GATE_VARS = (2, 3)
DA_SEEDS = (0, 1, 2)
LAM = {"RH": -0.2534, "T": 0.0, "U": 0.0, "V": 0.1102}   # C19m (T63, L110)
FLAG_KEY = {"TH": ("thermo", True), "HD": ("hdiff", True), "DO": ("doury", True),
            "L1": ("lags", "-1,0,1"), "L4": ("lags", "-4,-3,-2,-1,0,1,2,3,4"), "W96": ("width", 96)}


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


def build_c19(M, SLOT, R, hours):
    """train/exp/t63/t63_build.rebuild_c19 with the U-Net slot as an argument (members stored scored-only)."""
    tte = M["tte"]
    sc = hours(tte) % 3 == 0
    ts = tte[sc]
    hs = hours(ts)
    coef = M["coef"]
    alpha = coef[0, :, 3]
    ZA, LGBR, AR = (M[k] for k in ("ZOOA1", "LGBR", "AR"))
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
    ap.add_argument("--variants", required=True, help="comma list of t67_variants keys (the PREREG choice)")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    OUT = os.path.abspath(a.out)
    os.makedirs(OUT, exist_ok=True)
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    import pandas as pd
    from common import VARS, hours, find, write_submission
    import bh_repro as R
    vs = [v.strip() for v in a.variants.split(",") if v.strip()]
    assert vs and all(v in VARIANTS for v in vs) and len(set(vs)) == len(vs), vs
    tag = "t67_build" + ("_selftest" if a.self_test else "")
    rep = {"variants": vs, "self_test": a.self_test, "lam_C19m": LAM}
    dump = lambda: json.dump(rep, open(f"{OUT}/{tag}.json", "w"), indent=1, default=float)

    # ---- inputs, all checked before any work
    zp, mp, zm = one("C19.zip"), one("t62_members.npz"), one("C19m.zip")
    assert zp and sha256(zp) == C19_ZIP_SHA, f"C19.zip missing or wrong: {zp}"
    assert mp and sha256(mp) == MEMBERS_SHA, f"t62_members.npz missing or wrong: {mp}"
    assert zm and sha256(zm) == C19M_ZIP_SHA, f"C19m.zip missing or wrong: {zm}"
    da_files = [one(f"T52Da_full_s{s}_test_scored.npy") for s in DA_SEEDS]
    assert all(da_files), da_files
    rep["inputs"] = {"C19_zip": zp, "members": mp, "C19m_zip": zm, "da": {}, "variant_runs": {}}
    for s, f in zip(DA_SEEDS, da_files):
        j = json.load(open(f.replace("_test_scored.npy", ".json")))
        assert j["args"]["split"] == "full" and j["args"]["single_head"] and j["args"]["seed"] == s, j["args"]
        rep["inputs"]["da"][f"s{s}"] = {"file": f, "sha256": sha256(f)}
    vfiles = []
    if not a.self_test:
        for v in vs:
            for k in SEEDS:
                n = run_name(v, "full", k)
                f = one(f"{n}_test_scored.npy")
                assert f, f"missing full-data run {n}"
                j = json.load(open(f.replace("_test_scored.npy", ".json")))
                key, val = FLAG_KEY[v]
                assert (j["args"]["split"] == "full" and j["args"]["single_head"] and j["args"]["seed"] == k
                        and j["args"].get(key) == val), (n, j["args"])
                rep["inputs"]["variant_runs"][n] = {"file": f, "sha256": sha256(f)}
                vfiles.append(f)
    M = dict(np.load(mp))
    sample = pd.read_csv(find("sample_submission.csv"))

    def read_zip(p, name):
        with zipfile.ZipFile(p) as z:
            assert z.namelist() == [name], z.namelist()
            with z.open(name) as fh:
                c = pd.read_csv(fh)
        assert list(c.columns) == list(sample.columns) and (c["id"].values == sample["id"].values).all()
        return c

    c19, c19m = read_zip(zp, "C19.csv"), read_zip(zm, "C19m.csv")
    log("inputs ok", {k: v.shape for k, v in M.items()}, "variant runs", len(vfiles))

    def checks(c):
        num = c[VARS].to_numpy()
        return {"columns": list(c.columns) == list(sample.columns), "rows": len(c) == len(sample),
                "ids": bool(len(c) == len(sample) and (c["id"].values == sample["id"].values).all()),
                "finite": bool(np.isfinite(num).all()), "no_nan": not c.isna().any().any(),
                "RH_in_0_100": bool(c["RH"].between(0, 100).all()), "n_rows": int(len(c))}

    def diff(x, y):
        return {v: {"max_abs": float(np.abs(x[v].values - y[v].values).max()),
                    "mean_abs": float(np.abs(x[v].values - y[v].values).mean())} for v in VARS}

    def write_zip(sub_or_P, ts, name, desc):
        f = f"{OUT}/{name}.csv"
        if isinstance(sub_or_P, pd.DataFrame):
            sub_or_P.to_csv(f, index=False)
        else:
            write_submission(sub_or_P, ts, f)
        c = pd.read_csv(f)
        ck = checks(c)
        r = {"checks": ck, "sanity_pass": all(v for k, v in ck.items() if k != "n_rows"), "sha256_csv": sha256(f),
             "means": {v: float(c[v].mean()) for v in VARS}, "vs_C19": diff(c, c19), "vs_C19m": diff(c, c19m)}
        if r["sanity_pass"]:
            zp_ = f"{OUT}/{name}.zip"
            with zipfile.ZipFile(zp_, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
                z.write(f, arcname=f"{name}.csv")
            r["sha256_zip"] = sha256(zp_)
        mabs = r["vs_C19"]
        r["desc"] = desc + "; mean |diff vs C19| " + ", ".join(f"{v} {mabs[v]['mean_abs']:.4f}" for v in VARS)
        os.remove(f)
        return r, c

    # ---- 1. C19 rebuild
    P19, ts = build_c19(M, M["SLOT"], R, hours)
    f = f"{OUT}/C19_rebuilt.csv"
    write_submission(P19, ts, f)
    rb = pd.read_csv(f)
    rep["C19_rebuild"] = {"csv_sha256": sha256(f), "equals_zip_csv": sha256(f) == C19_CSV_SHA,
                          "max_abs_vs_zip": {v: float(np.abs(rb[v].values - c19[v].values).max()) for v in VARS}}
    os.remove(f)
    del rb, P19
    log("C19 rebuild:", json.dumps(rep["C19_rebuild"]))
    assert rep["C19_rebuild"]["equals_zip_csv"], rep["C19_rebuild"]
    dump()

    # ---- 2. widened Da slot
    seeds = [np.load(f).astype(np.float32) for f in da_files]
    n_sc = M["SLOT"].shape[0]
    for x in seeds:
        assert x.shape == M["SLOT"].shape and np.isfinite(x).all(), x.shape
    DA3 = np.mean(seeds, axis=0)                                        # as t62_build
    ENS = 2.0 * M["SLOT"].astype(np.float64) - DA3.astype(np.float64)
    resid = np.abs((0.5 * ENS + 0.5 * DA3).astype(np.float32) - M["SLOT"]).max()
    rep["ens_recovery"] = {"max_abs_slot_residual": float(resid), "ens_min": ENS.min((0, 1, 2)).tolist(),
                           "ens_max": ENS.max((0, 1, 2)).tolist()}
    assert np.isfinite(ENS).all() and resid < 1e-3, rep["ens_recovery"]
    if a.self_test:
        extra = [DA3.copy()]
    else:
        extra = [np.load(f).astype(np.float32) for f in vfiles]
    for x in extra:
        assert x.shape == (n_sc, 70, 35, 4) and np.isfinite(x).all(), x.shape
    DAv = np.mean(seeds + extra, axis=0)
    rep["n_da_runs"] = len(seeds) + len(extra)
    rep["DAv_minus_DA3_mean_abs"] = np.abs(DAv - DA3).mean((0, 1, 2)).tolist()
    SLOTv = (0.5 * ENS + 0.5 * DAv).astype(np.float32)
    rep["SLOTv_minus_SLOT_mean_abs"] = np.abs(SLOTv - M["SLOT"]).mean((0, 1, 2)).tolist()
    del seeds, extra
    log("Da slot:", rep["n_da_runs"], "runs; mean |DAv - DA3|", rep["DAv_minus_DA3_mean_abs"])
    dump()

    P20, ts2 = build_c19(M, SLOTv, R, hours)
    assert (ts2 == ts).all()
    name = "C20v" + ("_selftest" if a.self_test else "")
    desc = (f"C19 with the Da half of the U-Net slot = equal-weight mean of the 3 full-data Da seeds + 2 full-data seeds "
            f"of each T67 variant {'+'.join(vs)} ({rep['n_da_runs']} runs); everything else as C19")
    r20, c20 = write_zip(P20, ts, name, desc)
    rep[name] = r20
    log(name, "sanity", r20["sanity_pass"], "zip", r20.get("sha256_zip"), json.dumps(r20["vs_C19"]))
    del P20
    dump()

    # ---- 3. C20v+m: the C19m shift with D from the C19 members
    hs = hours(ts)
    G = M["ZOOA1"].astype(np.float64) - M["SLOT"].astype(np.float64)
    D = np.zeros((8, 70, 35, 4))
    nd = []
    for b, hh in enumerate(range(0, 24, 3)):
        m = hs == hh
        nd.append(int(m.sum()))
        D[b] = G[m].mean(0)
    del G
    assert len(set(nd)) == 1, nd
    pos = {k: i for i, k in enumerate(ts)}
    parts = sample["id"].str.split("_", expand=True)
    ti = parts[0].map(pos).values.astype(int)
    rr, cc = parts[1].astype(int).values, parts[2].astype(int).values
    Drow = D[hs[ti] // 3, rr, cc, :]
    rep["D_DD_over_N"] = {v: float(Drow[:, k] @ Drow[:, k] / len(sample)) for k, v in enumerate(VARS)}
    sub = pd.DataFrame({"id": sample["id"]})
    clip = 0
    for k, v in enumerate(VARS):
        x = c20[v].to_numpy(np.float64)
        x = np.round(x + LAM[v] * Drow[:, k], 3) if LAM[v] != 0 else x.copy()
        if v == "RH":
            clip = int(((x < 0) | (x > 100)).sum())
            x = np.clip(x, 0, 100)
        sub[v] = x
    namem = "C20vm" + ("_selftest" if a.self_test else "")     # = C20v+m (no '+' in file names)
    descm = (desc + "; plus the C19m period-mean shift lam RH -0.2534, V +0.1102 on D_v = test-period mean of "
             "(ZOOA1 - SLOT) of the C19 members (RH clipped, " + str(clip) + " values)")
    rm, cm = write_zip(sub, ts, namem, descm)
    rm["clip_RH"] = clip
    rm["shift_vs_C20v_minus_C19m_shift"] = {v: float(np.abs((cm[v].values - c20[v].values)
                                                            - (c19m[v].values - c19[v].values)).max()) for v in VARS}
    rep[namem] = rm
    log(namem, "sanity", rm["sanity_pass"], "zip", rm.get("sha256_zip"), "RH clip", clip, json.dumps(rm["vs_C19m"]))
    if a.self_test:
        mx = max(max(r20["vs_C19"][v]["max_abs"] for v in VARS), max(rm["vs_C19m"][v]["max_abs"] for v in VARS))
        rep["self_test_max_abs"] = mx
        rep["self_test_pass"] = bool(mx <= 0.0011 and r20["sanity_pass"] and rm["sanity_pass"])
    lines = [f"{k}: {rep[k]['desc']} | sanity {rep[k]['sanity_pass']} | csv sha256 {rep[k]['sha256_csv']} | zip sha256 "
             f"{rep[k].get('sha256_zip')}" for k in (name, namem)]
    open(f"{OUT}/{tag}.txt", "w").write("\n".join(lines) + "\n")
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    ok = r20["sanity_pass"] and rm["sanity_pass"] and (rep.get("self_test_pass", True))
    log("DONE", rep["minutes"], "min; pass", ok)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
