"""T78 build (private Kaggle CPU kernel bh-t78-build; odd/tasks/model-iteration.md T78, S37).  Never submits.

RH/T-only variants of C20d (clean) and C20dm (C20d + the C19m period-mean shift).  U and V stay exactly as the base.
Inputs: kernel outputs bh-t62-build (C19.zip, t62_members.npz) and bh-t66-build v2 (C20d.zip, C20dm.zip of add_tau10),
all sha256-checked, plus the competition data for the zoo refit.
  1. C19 and C19m rebuilt (train/exp/t66/t66_build.py logic); csv sha256 must equal the known csvs.
  2. zoo refit on all training days: t66_lib.member66 with ["base", "tau10", "tau20"] in one pass.
     Z10 = C20d zoo (ZOOA1 at 00 UTC, (5 ZOOA1 + DRY_tau10) / 6 at 03..21 UTC), Z20 the same with DRY_tau20,
     ZDT = Z10 with the RH and T channels of Z20 (U/V of Z10, so the U/V gate and blend are untouched).
  3. C20d and C20dm rebuilt with Z10 and the C19 rollout weights; csv sha256 must equal C20d.zip / C20dm.zip.
  4. candidates (rollout weight w taken proportionally from the other slots, as T58/t62_build.rollout_coef):
       R20     : rollout RH/T 0.20 (U 0, V 0.10 unchanged), zoo Z10
       R25     : rollout RH/T 0.25, zoo Z10
       DT20    : C19 rollout weights, zoo ZDT
       R20DT20 : rollout RH/T 0.20, zoo ZDT
     clean   C20d_<X>  = assembly + U/V gate (t63_build.rebuild_c19 arithmetic);
     shifted C20dm_<X> = C20d_<X> + the C19m shift (lambda RH -0.2534, V +0.1102, D from the C19 members).
  5. per zip: sanity checks, U and V columns identical to the base csv (C20d or C20dm), sha256; t78_build.json, *.txt.

  python train/exp/t78/t78_build.py --out /kaggle/working/out
"""
import argparse, glob, hashlib, json, os, sys, time, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "t66"), os.path.join(HERE, "..", "t63"), os.path.join(HERE, "..", "t29"),
                os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "..", "nb")]
C19_ZIP_SHA = "9852fa6e7d7ce705e134c75bc7bb30bff15b0a6ad57cac500f85fbfcc64c0734"
C19_CSV_SHA = "b84a3320d86f3f45b5cf83353360bdc8c0cfeada3c29406947a14882b46c96f5"
MEMBERS_SHA = "4460ea4058f3e397c15ea26015a00e397bebbabe628c2dabec88a029368df9be"
C19M_CSV_SHA = "509989b3e17080e0ac4547bc16afde2f7b260e0411b2f690e7024893bcca6315"
C20D_ZIP_SHA = "95290158cd5a0b93fe498d065218aff40a05a05db50a2dfe41ca573b7b24a790"   # bh-t66-build-add_tau10
C20D_CSV_SHA = "16bc87623115fe60e0341837fe30f72a5f5564040c405da514e4cab3e9e04b42"
C20DM_ZIP_SHA = "b917e806674ab5be5c55331f9d5dee2da24be43185690ff2f442141728b94b96"
C20DM_CSV_SHA = "fa50f3cb2fc5371bdb8faca76835d56ab55b7d126b1f638ad9ec0a2337f8c4f5"
LAM = {"RH": -0.2534, "T": 0.0, "U": 0.0, "V": 0.1102}          # C19m (L110)
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])                         # t62_build.W_R19
KAPPA, D0 = 0.12, 1.5
GATE_VARS = (2, 3)
CANDS = {"R20": (np.array([0.20, 0.20, 0.0, 0.10]), "Z10"),
         "R25": (np.array([0.25, 0.25, 0.0, 0.10]), "Z10"),
         "DT20": (W_R19, "ZDT"),
         "R20DT20": (np.array([0.20, 0.20, 0.0, 0.10]), "ZDT")}
DESC = {"R20": "rollout slot weight RH/T 0.20 (from 0.15, taken proportionally from the other slots)",
        "R25": "rollout slot weight RH/T 0.25 (from 0.15, taken proportionally from the other slots)",
        "DT20": "dry zoo member DRY_tau20 instead of DRY_tau10 for RH/T ((5 ZOOA1 + DRY_tau20) / 6 at 03-21 UTC)",
        "R20DT20": "rollout slot weight RH/T 0.20 and dry zoo member DRY_tau20 for RH/T"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def one(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    return hits[0] if hits else None


def rebuild(M, ZA, wv, R, hours):
    """train/exp/t63/t63_build.rebuild_c19 with the zoo ZA and the rollout weights wv as parameters."""
    import t63_build as T63
    tte = M["tte"]
    sc = hours(tte) % 3 == 0
    ts = tte[sc]
    hs = hours(ts)
    coef = M["coef"]
    alpha = coef[0, :, 3]
    SLOT, LGBR, AR = (M[k] for k in ("SLOT", "LGBR", "AR"))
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
    return P, ts, Cr


def main():
    import t66_lib as D6
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    OUT = os.path.abspath(a.out)
    os.makedirs(OUT, exist_ok=True)
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    import pandas as pd
    from common import VARS, hours, find, write_submission
    import bh_repro as R
    import t63_build as T63
    import zoo
    rep = {"lam": LAM, "candidates": {k: {"w_rollout": w.tolist(), "zoo": z, "desc": DESC[k]} for k, (w, z) in CANDS.items()}}
    dump = lambda: json.dump(rep, open(f"{OUT}/t78_build.json", "w"), indent=1, default=float)

    # ---- inputs
    zp, mp = one("C19.zip"), one("t62_members.npz")
    assert zp and sha256(zp) == C19_ZIP_SHA, f"C19.zip missing or wrong: {zp}"
    assert mp and sha256(mp) == MEMBERS_SHA, f"t62_members.npz missing or wrong: {mp}"
    z20, z20m = one("C20d.zip"), one("C20dm.zip")
    rep["inputs"] = {"C19_zip": zp, "members": mp, "C20d_zip": z20, "C20dm_zip": z20m,
                     "C20d_zip_sha_ok": bool(z20 and sha256(z20) == C20D_ZIP_SHA),
                     "C20dm_zip_sha_ok": bool(z20m and sha256(z20m) == C20DM_ZIP_SHA)}
    log("inputs", json.dumps(rep["inputs"]))
    assert rep["inputs"]["C20d_zip_sha_ok"] and rep["inputs"]["C20dm_zip_sha_ok"], rep["inputs"]
    M = dict(np.load(mp))
    sample = pd.read_csv(find("sample_submission.csv"))

    def read_zip(p, name):
        with zipfile.ZipFile(p) as z:
            assert z.namelist() == [name], z.namelist()
            with z.open(name) as fh:
                return pd.read_csv(fh)

    c19, c20_ref, c20m_ref = read_zip(zp, "C19.csv"), read_zip(z20, "C20d.csv"), read_zip(z20m, "C20dm.csv")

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

    # ---- 1. C19 and C19m rebuilds
    P19, ts, _ = rebuild(M, M["ZOOA1"], W_R19, R, hours)
    f = f"{OUT}/C19_rebuilt.csv"
    write_submission(P19, ts, f)
    rep["C19_rebuild"] = {"csv_sha256": sha256(f), "equals_zip_csv": sha256(f) == C19_CSV_SHA}
    os.remove(f)
    del P19
    log("C19 rebuild:", json.dumps(rep["C19_rebuild"]))
    assert rep["C19_rebuild"]["equals_zip_csv"]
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

    s19m, clip19 = shifted(c19)
    f = f"{OUT}/C19m_rebuilt.csv"
    s19m.to_csv(f, index=False)
    rep["C19m_rebuild"] = {"csv_sha256": sha256(f), "equals_t63_combo_csv": sha256(f) == C19M_CSV_SHA, "RH_clip": clip19}
    os.remove(f)
    del s19m
    log("C19m rebuild:", json.dumps(rep["C19m_rebuild"]))
    assert rep["C19m_rebuild"]["equals_t63_combo_csv"]
    dump()

    # ---- 2. zoo refit: base, tau10, tau20 in one pass
    tz = time.time()
    ctx = zoo.Context()
    tri, pri = ctx.rows("full")
    assert (ctx.t[pri] == M["tte"]).all()
    msc = hours(ctx.t[pri]) % 3 == 0
    assert (ctx.t[pri][msc] == ts).all()
    m03 = hs != 0
    names = ["base", "tau10", "tau20"]
    mem = {k: [] for k in names}
    secs = {}
    for n in D6.Z5:
        t1 = time.time()
        o = D6.member66(ctx, tri, pri, names, **zoo.ZOO[n])
        for k in names:
            mem[k].append(o[k][msc])
        secs[n] = round(time.time() - t1, 1)
        log(f"member66 {n} {secs[n]} s")
    del ctx, o
    ZA = M["ZOOA1"]
    zb = D6.mean_members([P[m03] for P in mem["base"]])
    rep["zoo_refit"] = {"seconds": secs, "minutes": round((time.time() - tz) / 60, 2),
                        "base_vs_ZOOA1_03_21_max_abs": np.abs(zb - ZA[m03]).max((0, 1, 2)).tolist()}
    assert max(rep["zoo_refit"]["base_vs_ZOOA1_03_21_max_abs"]) < 1e-2, rep["zoo_refit"]
    Z = {}
    for x in ("tau10", "tau20"):
        Dx = D6.mean_members([P[m03] for P in mem[x]])
        ZN = ZA.copy()
        ZN[m03] = D6.clip_rh((np.float32(5) * ZA[m03] + Dx) / np.float32(6))      # t66_build add_x
        assert np.isfinite(ZN).all()
        Z[x] = ZN
        rep["zoo_refit"][f"DRY_{x}_minus_ZOOA1_03_21_mean"] = (Dx - ZA[m03]).mean((0, 1, 2)).tolist()
    del mem
    Z10 = Z["tau10"]
    ZDT = Z10.copy()
    ZDT[..., :2] = Z["tau20"][..., :2]
    assert np.array_equal(ZDT[..., 2:], Z10[..., 2:])
    ZOOS = {"Z10": Z10, "ZDT": ZDT}
    rep["zoo_refit"]["ZDT_minus_Z10_03_21_mean_abs"] = np.abs(ZDT[m03] - Z10[m03]).mean((0, 1, 2)).tolist()
    log("zoo:", json.dumps(rep["zoo_refit"]))
    dump()

    zips = {}

    def emit(name, df_or_path, base_df, base_name, desc, extra=None):
        f = f"{OUT}/{name}.csv"
        if isinstance(df_or_path, str):
            assert df_or_path == f, (df_or_path, f)
        else:
            df_or_path.to_csv(f, index=False)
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
        log(name, "sanity", ck, "zip", r.get("sha256_zip"))
        rep["zips"] = zips
        dump()
        return c

    def assemble(wv, zname, f):
        """write_submission csv at f (as t66_build writes C20d); returns (frame read back, coefficients)."""
        P, ts2, Cr = rebuild(M, ZOOS[zname], wv, R, hours)
        assert (ts2 == ts).all()
        write_submission(P, ts, f)
        del P
        return pd.read_csv(f), Cr

    # ---- 3. C20d / C20dm rebuild checks
    f = f"{OUT}/_tmp.csv"
    c20, _ = assemble(W_R19, "Z10", f)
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

    # ---- 4. candidates
    for k, (wv, zname) in CANDS.items():
        c, Cr = assemble(wv, zname, f"{OUT}/C20d_{k}.csv")
        emit(f"C20d_{k}", f"{OUT}/C20d_{k}.csv", c20_ref, "C20d", f"C20d with {DESC[k]}; U and V as C20d",
             {"coef_RH_T": Cr[:, :2].tolist()})
        sm, clip = shifted(c)
        emit(f"C20dm_{k}", sm, c20m_ref, "C20dm",
             f"C20dm with {DESC[k]} (C20d_{k} + the C19m shift, lambda RH -0.2534, V +0.1102; RH clipped); "
             "U and V as C20dm", {"RH_clip": clip})
        del c, sm
    rep["all_sanity_pass"] = all(r["sanity_pass"] for r in zips.values())
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("DONE", rep["minutes"], "min; all sanity", rep["all_sanity_pass"])
    assert rep["all_sanity_pass"]


if __name__ == "__main__":
    main()
