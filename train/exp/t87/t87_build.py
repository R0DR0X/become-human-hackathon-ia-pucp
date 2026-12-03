"""T87 build (private Kaggle CPU kernel bh-t87-build; odd/tasks/model-iteration.md T87, S41/S42; PREREG.md).  Never
submits.  Copy of train/exp/t77/t77_build.py with the Da half of the slot = the full-data Da-FT seeds (bh-t87):
  DAf = mean of T87Da_full_s{0,1,2}_ft_test_scored.npy (bh-t52-da weights fine-tuned on Jun 1-30); with --uv base its
  U/V channels are DA3 (the original Da) instead (PREREG take_UV false).  SLOTf = 0.5 ENS + 0.5 DAf.
  C27f = C20d with SLOTf (gate on the new slot); C27fm = C27f + the C19m shift.
  python train/exp/t87/t87_build.py --out /kaggle/working/out --uv ft|base [--self-test]

Original T77 docstring (steps 1, 2 and 4 unchanged; step 3 as above):

Inputs (private kernel outputs attached as sources, all sha256-checked before any work):
  bh-t62-build : C19.zip, t62_members.npz (scored-row C19 members SLOT = 0.5 ens20 + 0.5 Da3, ZOOA1, LGBR, AR, H0, ...)
  bh-t66-build : t66_zoo.npz (ZN = the C20d zoo slot, add_tau10), C20d.zip, C20dm.zip (the T66 add_tau10 build)
  bh-t52-da    : T52Da_full_s{0,1,2}_test_scored.npy (the 3 full-data Da seeds of C18a/C19/C20d)
  bh-t77-full  : T77<x>_full_s{0,1,2}_test_scored.npy (the 3 full-data Da-dry seeds of the chosen config x)
Steps:
  1. C19 rebuilt from the members (train/exp/t67/t67_build.build_c19 logic: C19 assembly + U/V gate); csv sha256 must
     equal C19.zip's csv.
  2. C20d rebuilt = step 1 with ZOOA1 replaced by ZN; csv sha256 must equal the T66 C20d csv (16bc8762...) and the csv
     inside bh-t66-build C20d.zip.  C20dm rebuilt = C20d + the C19m shift (lam RH -0.2534, V +0.1102; D_v = test-period
     mean of the C19 members' ZOOA1 - SLOT per scored hour x pixel; rounded to 3 decimals, RH clipped); csv sha256 must
     equal the T66 C20dm csv (fa50f3cb...).
  3. Da-dry slot: DA3 = mean of the 3 T52 Da seeds; ENS = 2 SLOT - DA3; DAy = mean of the 3 Da-dry seeds;
     SLOTy = 0.5 ENS + 0.5 DAy.  C20dy = C20d with SLOTy (gate included, acting on the new slot); C20dym = C20dy + the
     same C19m shift (same lam, same D from the C19 members) = "C20dy+m".
  4. Sanity checks (columns, ids, rows, finite, no NaN, RH in [0, 100]), csv/zip sha256, mean |diff| vs C20d / C20dm.
--self-test: DAy = DA3 (no T77 runs needed), so C20dy must equal C20d and C20dym must equal C20dm up to the 3-decimal
rounding (max |diff| <= 0.0011).

  python train/exp/t77/t77_build.py --out /kaggle/working/out --config tau10 [--self-test]
"""
import argparse, glob, hashlib, json, os, sys, time, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "..", "nb")]
from t87_runs import SEEDS, WINDOWS, run_name, args_ok

C19_ZIP_SHA = "9852fa6e7d7ce705e134c75bc7bb30bff15b0a6ad57cac500f85fbfcc64c0734"
C19_CSV_SHA = "b84a3320d86f3f45b5cf83353360bdc8c0cfeada3c29406947a14882b46c96f5"
MEMBERS_SHA = "4460ea4058f3e397c15ea26015a00e397bebbabe628c2dabec88a029368df9be"
ZOO66_SHA = "fa618eeea952076c2f2d29fc5ae74ec1e4598eec2c3be0d11aea7f8e13891b2e"     # t66/out/bh-t66-build-add_tau10
C20D_ZIP_SHA = "95290158cd5a0b93fe498d065218aff40a05a05db50a2dfe41ca573b7b24a790"
C20DM_ZIP_SHA = "b917e806674ab5be5c55331f9d5dee2da24be43185690ff2f442141728b94b96"
C20D_CSV_SHA = "16bc87623115fe60e0341837fe30f72a5f5564040c405da514e4cab3e9e04b42"
C20DM_CSV_SHA = "fa50f3cb2fc5371bdb8faca76835d56ab55b7d126b1f638ad9ec0a2337f8c4f5"
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])          # t62_build.W_R19
KAPPA, D0 = 0.12, 1.5                               # t62_build gate
GATE_VARS = (2, 3)
DA_SEEDS = (0, 1, 2)
LAM = {"RH": -0.2534, "T": 0.0, "U": 0.0, "V": 0.1102}   # C19m (T63, L110)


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


def rollout_coef(coef, wv):
    """Copy of train/exp/t62/t62_build.rollout_coef (as t67_build)."""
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
    """train/exp/t67/t67_build.build_c19 with the zoo slot as an argument too."""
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
    ap.add_argument("--uv", required=True, choices=("ft", "base"), help="bh-t87-eval decision build_uv")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    OUT = os.path.abspath(a.out)
    os.makedirs(OUT, exist_ok=True)
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    import pandas as pd
    from common import VARS, hours, find, write_submission
    import bh_repro as R
    tag = "t87_build" + ("_selftest" if a.self_test else "")
    rep = {"uv": a.uv, "self_test": a.self_test, "lam_C19m": LAM, "ft_window": WINDOWS["full"]["ft"]}
    dump = lambda: json.dump(rep, open(f"{OUT}/{tag}.json", "w"), indent=1, default=float)

    # ---- inputs, all checked before any work
    zp, mp = one("C19.zip", C19_ZIP_SHA), one("t62_members.npz", MEMBERS_SHA)
    zn = one("t66_zoo.npz", ZOO66_SHA)
    zd, zdm = one("C20d.zip", C20D_ZIP_SHA), one("C20dm.zip", C20DM_ZIP_SHA)
    for k, v in {"C19.zip": zp, "t62_members.npz": mp, "t66_zoo.npz": zn, "C20d.zip": zd, "C20dm.zip": zdm}.items():
        assert v, f"{k} missing or wrong sha256"
    da_files = [one(f"T52Da_full_s{s}_test_scored.npy") for s in DA_SEEDS]
    assert all(da_files), da_files
    rep["inputs"] = {"C19_zip": zp, "members": mp, "t66_zoo": zn, "C20d_zip": zd, "C20dm_zip": zdm, "da": {}, "ft": {}}
    for s, f in zip(DA_SEEDS, da_files):
        j = json.load(open(f.replace("_test_scored.npy", ".json")))
        assert j["args"]["split"] == "full" and j["args"]["single_head"] and j["args"]["seed"] == s, j["args"]
        rep["inputs"]["da"][f"s{s}"] = {"file": f, "sha256": sha256(f)}
    yfiles = []
    if not a.self_test:
        for k in SEEDS:
            n = run_name("full", k)
            f = one(f"{n}_ft_test_scored.npy")
            assert f, f"missing full-data fine-tuned run {n}"
            j = json.load(open(f.replace("_ft_test_scored.npy", ".json")))
            assert args_ok(j, "full", k), (n, j["args"], j.get("init"))
            rep["inputs"]["ft"][n] = {"file": f, "sha256": sha256(f), "init": j["init"], "ft": {
                x: j["ft"]["ft"][x] for x in ("window", "rows", "first_row", "last_row", "n_days", "steps", "lr")}}
            yfiles.append(f)
    M = dict(np.load(mp))
    Z66 = np.load(zn)
    ZN = Z66["ZN"]
    assert ZN.shape == M["ZOOA1"].shape and (Z66["tte_scored"] == M["tte"][hours(M["tte"]) % 3 == 0]).all()
    assert str(Z66["config"]) == "add_tau10", Z66["config"]
    sample = pd.read_csv(find("sample_submission.csv"))

    def read_zip(p, name):
        with zipfile.ZipFile(p) as z:
            assert z.namelist() == [name], z.namelist()
            with z.open(name) as fh:
                c = pd.read_csv(fh)
        assert list(c.columns) == list(sample.columns) and (c["id"].values == sample["id"].values).all()
        return c

    c19, c20d, c20dm = read_zip(zp, "C19.csv"), read_zip(zd, "C20d.csv"), read_zip(zdm, "C20dm.csv")
    log("inputs ok", {k: v.shape for k, v in M.items()}, "ft runs", len(yfiles))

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
    f = csv_of(P19, ts, "C19_rebuilt")
    rep["C19_rebuild"] = {"csv_sha256": sha256(f), "equals_zip_csv": sha256(f) == C19_CSV_SHA}
    os.remove(f)
    del P19
    log("C19 rebuild:", json.dumps(rep["C19_rebuild"]))
    assert rep["C19_rebuild"]["equals_zip_csv"], rep["C19_rebuild"]

    # ---- 2. C20d / C20dm rebuild
    hs = hours(ts)
    G = M["ZOOA1"].astype(np.float64) - M["SLOT"].astype(np.float64)       # D from the C19 members (t63 / t66)
    D = np.stack([G[hs == hh].mean(0) for hh in range(0, 24, 3)])
    del G
    pos = {k: i for i, k in enumerate(ts)}
    parts = sample["id"].str.split("_", expand=True)
    ti = parts[0].map(pos).values.astype(int)
    Drow = D[hs[ti] // 3, parts[1].astype(int).values, parts[2].astype(int).values, :]

    def shifted(base_df):
        """t63 / t66 emit: base + lam_v D_v, rounded to 3 decimals, RH clipped afterwards."""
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

    P20, ts2 = build_c19(M, M["SLOT"], ZN, R, hours)
    assert (ts2 == ts).all()
    f = csv_of(P20, ts, "C20d_rebuilt")
    c20d_rb = pd.read_csv(f)
    rep["C20d_rebuild"] = {"csv_sha256": sha256(f), "equals_t66_csv": sha256(f) == C20D_CSV_SHA,
                           "max_abs_vs_t66_zip": {v: d_["max_abs"] for v, d_ in diff(c20d_rb, c20d).items()}}
    os.remove(f)
    del P20
    s, clip = shifted(c20d_rb)
    f = f"{OUT}/C20dm_rebuilt.csv"
    s.to_csv(f, index=False)
    rep["C20dm_rebuild"] = {"csv_sha256": sha256(f), "equals_t66_csv": sha256(f) == C20DM_CSV_SHA, "RH_clip": clip,
                            "max_abs_vs_t66_zip": {v: d_["max_abs"] for v, d_ in diff(pd.read_csv(f), c20dm).items()}}
    os.remove(f)
    log("C20d rebuild:", json.dumps(rep["C20d_rebuild"]), "C20dm rebuild:", json.dumps(rep["C20dm_rebuild"]))
    assert rep["C20d_rebuild"]["equals_t66_csv"] and rep["C20dm_rebuild"]["equals_t66_csv"], rep
    dump()

    # ---- 3. Da-FT slot
    seeds = [np.load(f).astype(np.float32) for f in da_files]
    for x in seeds:
        assert x.shape == M["SLOT"].shape and np.isfinite(x).all(), x.shape
    DA3 = np.mean(seeds, axis=0)
    ENS = 2.0 * M["SLOT"].astype(np.float64) - DA3.astype(np.float64)
    resid = np.abs((0.5 * ENS + 0.5 * DA3).astype(np.float32) - M["SLOT"]).max()
    rep["ens_recovery"] = {"max_abs_slot_residual": float(resid)}
    assert np.isfinite(ENS).all() and resid < 1e-3, rep["ens_recovery"]
    ys = [DA3.copy()] if a.self_test else [np.load(f).astype(np.float32) for f in yfiles]
    for x in ys:
        assert x.shape == M["SLOT"].shape and np.isfinite(x).all(), x.shape
    DAy = np.mean(ys, axis=0)
    if a.uv == "base":                                  # PREREG take_UV false: U/V from the original Da
        DAy[..., 2:] = DA3[..., 2:]
    rep["DAy_minus_DA3"] = {"mean": (DAy - DA3).mean((0, 1, 2)).tolist(),
                            "mean_abs": np.abs(DAy - DA3).mean((0, 1, 2)).tolist()}
    SLOTy = (0.5 * ENS + 0.5 * DAy).astype(np.float32)
    del seeds, ys
    log("Da-FT slot: mean |DAf - DA3|", rep["DAy_minus_DA3"]["mean_abs"])
    dump()

    zips = {}
    sfx = "_selftest" if a.self_test else ""

    def emit(name, df, refs, desc, extra=None):
        """df: a DataFrame, or None when OUT/<name>.csv was already written by write_submission."""
        f = f"{OUT}/{name}.csv"
        if df is not None:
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
        os.remove(f)
        zips[name] = r
        log(name, "sanity", r["sanity_pass"], "zip", r.get("sha256_zip"))
        return c

    Py, ts3 = build_c19(M, SLOTy, ZN, R, hours)
    assert (ts3 == ts).all()
    csv_of(Py, ts, "C27f" + sfx)
    del Py
    desc = ("C20d with the Da half of the U-Net slot = mean of the 3 full-data Da seeds (bh-t52-da) fine-tuned on "
            "Jun 1-30 (4 epochs, lr 1.5e-4 cosine to 0, T87 PREREG)"
            + (" for all variables" if a.uv == "ft" else " for RH/T, original Da for U/V")
            + "; everything else as C20d (gate on the new slot)")
    cy = emit("C27f" + sfx, None, {"C20d": c20d, "C19": c19}, desc)
    sm, clip = shifted(cy)
    emit("C27fm" + sfx, sm, {"C20dm": c20dm, "C19": c19},
         desc + "; plus the C19m period-mean shift (lam RH -0.2534, V +0.1102, D from the C19 members), RH clipped",
         {"RH_clip": clip})
    rep["zips"] = zips
    ok = all(r["sanity_pass"] for r in zips.values())
    if a.self_test:
        mx = max(zips["C27f" + sfx]["vs_C20d"][v]["max_abs"] for v in VARS)
        mxm = max(zips["C27fm" + sfx]["vs_C20dm"][v]["max_abs"] for v in VARS)
        rep["self_test_max_abs"] = [mx, mxm]
        rep["self_test_pass"] = bool(mx <= 0.0011 and mxm <= 0.0011)
        ok = ok and rep["self_test_pass"]
    open(f"{OUT}/{tag}.txt", "w").write("".join(
        f"{k}: {r['desc']} | sanity {r['sanity_pass']} | csv sha256 {r['sha256_csv']} | zip sha256 {r.get('sha256_zip')}\n"
        for k, r in zips.items()))
    rep["all_pass"] = ok
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("DONE", rep["minutes"], "min; pass", ok)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
