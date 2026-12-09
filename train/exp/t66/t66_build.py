"""T66 build (private Kaggle CPU kernel bh-t66-build; T66, S32; rules in train/exp/t66/PREREG.md).  Never submits.

Inputs: kernel output bh-t62-build (C19.zip, t62_members.npz: scored-row SLOT, ZOO5, ZOOA1, LGBR, AR, H0, tte, coef,
d_test), both sha256-checked, plus the competition data for the zoo refit.
  1. C19 rebuilt from the members with train/exp/t63/t63_build.rebuild_c19; csv sha256 must equal C19.zip's csv.
  2. C19m rebuilt with the period-mean shift (lambda RH -0.2534, V +0.1102; D_v = test-period mean of ZOOA1 - SLOT per
     scored hour x pixel, as t63_build); csv sha256 must equal bh-t63-combo's C19m csv.
  3. zoo refit on all training days with t66_lib.member66: base (checked against ZOOA1 at 03..21 UTC) and DRY_x.
  4. C20d  = C19 with the zoo slot of --config (add_x: (5 ZOOA1 + DRY_x) / 6; rep_x: DRY_x; 00 UTC rows = ZOOA1),
             gate included (rebuild_c19 with ZOOA1 replaced).
     C20dm = C20d + the same shift as C19m (same lambda, same D from the C19 members) = "C20d+m".
  5. Sanity checks and sha256 for both zips; t66_build.json, C20d.txt, C20dm.txt.

  python train/exp/t66/t66_build.py --out /kaggle/working/out --config add_w3
"""
import argparse, glob, hashlib, json, os, sys, time, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "t63"), os.path.join(HERE, "..", "t29"), os.path.join(HERE, "..", ".."),
                os.path.join(HERE, "..", "..", "nb")]
C19_ZIP_SHA = "9852fa6e7d7ce705e134c75bc7bb30bff15b0a6ad57cac500f85fbfcc64c0734"
C19_CSV_SHA = "b84a3320d86f3f45b5cf83353360bdc8c0cfeada3c29406947a14882b46c96f5"
MEMBERS_SHA = "4460ea4058f3e397c15ea26015a00e397bebbabe628c2dabec88a029368df9be"
C19M_CSV_SHA = "509989b3e17080e0ac4547bc16afde2f7b260e0411b2f690e7024893bcca6315"
LAM = {"RH": -0.2534, "T": 0.0, "U": 0.0, "V": 0.1102}          # C19m (L110)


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
    import t66_lib as D6
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", required=True, choices=D6.ORDER)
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
    rep = {"config": a.config, "lam": LAM}
    dump = lambda: json.dump(rep, open(f"{OUT}/t66_build.json", "w"), indent=1, default=float)

    # ---- inputs
    zp, mp = one("C19.zip"), one("t62_members.npz")
    assert zp and sha256(zp) == C19_ZIP_SHA, f"C19.zip missing or wrong: {zp}"
    assert mp and sha256(mp) == MEMBERS_SHA, f"t62_members.npz missing or wrong: {mp}"
    M = dict(np.load(mp))
    sample = pd.read_csv(find("sample_submission.csv"))
    with zipfile.ZipFile(zp) as z:
        assert z.namelist() == ["C19.csv"], z.namelist()
        with z.open("C19.csv") as fh:
            c19 = pd.read_csv(fh)
    rep["inputs"] = {"C19_zip": zp, "members": mp}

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

    # ---- 1. C19 rebuild
    P19, ts = T63.rebuild_c19(M, R, hours)
    f = f"{OUT}/C19_rebuilt.csv"
    write_submission(P19, ts, f)
    rep["C19_rebuild"] = {"csv_sha256": sha256(f), "equals_zip_csv": sha256(f) == C19_CSV_SHA,
                          "max_abs_vs_zip": diff(pd.read_csv(f), c19)}
    os.remove(f)
    del P19
    log("C19 rebuild:", json.dumps({k: v for k, v in rep["C19_rebuild"].items() if k != "max_abs_vs_zip"}))
    assert rep["C19_rebuild"]["equals_zip_csv"]
    dump()

    # ---- 2. D_v and the shift (t63_build logic), checked by rebuilding C19m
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
    N = len(sample)

    def shifted(base_df):
        """t63_build emit: base + lam_v D_v, rounded to 3 decimals, RH clipped afterwards."""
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
    c19m = pd.read_csv(f)
    os.remove(f)
    log("C19m rebuild:", json.dumps(rep["C19m_rebuild"]))
    assert rep["C19m_rebuild"]["equals_t63_combo_csv"]
    dump()

    # ---- 3. zoo refit on all training days
    use, x = a.config.split("_")
    tz = time.time()
    ctx = zoo.Context()
    tri, pri = ctx.rows("full")
    assert (ctx.t[pri] == M["tte"]).all()
    msc = hours(ctx.t[pri]) % 3 == 0
    assert (ctx.t[pri][msc] == ts).all()
    m03 = hs != 0
    base, dry, secs = [], [], {}
    for n in D6.Z5:
        t1 = time.time()
        o = D6.member66(ctx, tri, pri, ["base", x], **zoo.ZOO[n])
        base.append(o["base"][msc])
        dry.append(o[x][msc])
        secs[n] = round(time.time() - t1, 1)
        log(f"member66 {n} {secs[n]} s")
    del ctx
    ZA = M["ZOOA1"]
    zb = D6.mean_members([P[m03] for P in base])
    rep["zoo_refit"] = {"seconds": secs, "minutes": round((time.time() - tz) / 60, 2),
                        "base_vs_ZOOA1_03_21_max_abs": np.abs(zb - ZA[m03]).max((0, 1, 2)).tolist()}
    assert max(rep["zoo_refit"]["base_vs_ZOOA1_03_21_max_abs"]) < 1e-2, rep["zoo_refit"]
    Dx = D6.mean_members([P[m03] for P in dry])
    ZN = ZA.copy()
    if use == "add":
        ZN[m03] = D6.clip_rh((np.float32(5) * ZA[m03] + Dx) / np.float32(6))
    else:
        ZN[m03] = Dx
    assert np.isfinite(ZN).all()
    rep["zoo_refit"]["DRY_minus_ZOOA1_03_21_mean"] = (Dx - ZA[m03]).mean((0, 1, 2)).tolist()
    rep["zoo_refit"]["DRY_minus_ZOOA1_03_21_mean_abs"] = np.abs(Dx - ZA[m03]).mean((0, 1, 2)).tolist()
    rep["zoo_refit"]["ZN_minus_ZOOA1_03_21_mean_abs"] = np.abs(ZN[m03] - ZA[m03]).mean((0, 1, 2)).tolist()
    log("zoo:", json.dumps(rep["zoo_refit"]))
    dump()

    # ---- 4. C20d and C20dm
    M2 = dict(M)
    M2["ZOOA1"] = ZN
    P20, ts2 = T63.rebuild_c19(M2, R, hours)
    assert (ts2 == ts).all()
    np.savez(f"{OUT}/t66_zoo.npz", ZN=ZN, tte_scored=ts, config=a.config)

    zips = {}

    def emit(name, df_or_path, ref, ref_name, desc, extra=None):
        f = f"{OUT}/{name}.csv"
        if isinstance(df_or_path, str):
            pass
        else:
            df_or_path.to_csv(f, index=False)
        c = pd.read_csv(f)
        ck = checks(c)
        r = {"checks": ck, f"vs_{ref_name}": diff(c, ref), "vs_C19": diff(c, c19),
             "means": {v: float(c[v].mean()) for v in VARS}, "sha256_csv": sha256(f), **(extra or {})}
        r["sanity_pass"] = all(v for k, v in ck.items() if k != "n_rows")
        if r["sanity_pass"]:
            zp_ = f"{OUT}/{name}.zip"
            with zipfile.ZipFile(zp_, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
                z.write(f, arcname=f"{name}.csv")
            r["sha256_zip"] = sha256(zp_)
        mabs = r[f"vs_{ref_name}"]
        r["desc"] = desc + f"; mean |{name}-{ref_name}| " + ", ".join(f"{v} {mabs[v]['mean_abs']:.4f}" for v in VARS)
        open(f"{OUT}/{name}.txt", "w").write(f"{name}: {r['desc']} | sanity {r['sanity_pass']} | csv sha256 "
                                             f"{r['sha256_csv']} | zip sha256 {r.get('sha256_zip')}\n")
        os.remove(f)
        zips[name] = r
        log(name, "sanity", ck, "zip", r.get("sha256_zip"))
        return c

    zdesc = (f"(5 ZOOA1 + DRY_{x}) / 6" if use == "add" else f"DRY_{x}")
    f20 = f"{OUT}/C20d.csv"
    write_submission(P20, ts, f20)
    del P20
    c20 = emit("C20d", f20, c19, "C19",
               f"C19 with the zoo slot at 03-21 UTC = {zdesc} (DRY_{x} = zoo5 a1 refit with the T66 dry-onset weight "
               f"{x}, all training days; config {a.config}, T66 PREREG); everything else as C19")
    s20m, clip20 = shifted(c20)
    emit("C20dm", s20m, c19m, "C19m",
         "C20d+m: C20d + the C19m period-mean shift (lambda RH -0.2534, V +0.1102, D from the C19 members); RH clipped",
         {"RH_clip": clip20})
    rep["zips"] = zips
    rep["all_sanity_pass"] = all(r["sanity_pass"] for r in zips.values())
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("DONE", rep["minutes"], "min; all sanity", rep["all_sanity_pass"])
    assert rep["all_sanity_pass"]


if __name__ == "__main__":
    main()
