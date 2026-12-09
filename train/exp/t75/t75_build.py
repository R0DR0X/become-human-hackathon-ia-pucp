"""T75 build (private Kaggle CPU kernel bh-t75-build; odd/tasks/model-iteration.md T75, S37; rules in
train/exp/t75/PREREG.md).  Never submits.

Inputs (sha256-checked as in train/exp/t74/t74_build.py): bh-t62-build t62_members.npz (scored-row SLOT, ZOOA1, LGBR,
AR, H0, tte, coef, d_test), bh-t66-build v2 (add_tau10) t66_zoo.npz (ZN), C20d.zip, C20dm.zip; and the full-data
hour-local LightGBM test predictions LGBh_full_*.npz (t75_lgb.py --ctx full, attached kernel outputs).
  1. C20d rebuilt (t63_build.rebuild_c19 with ZOOA1 -> ZN): csv sha256 must equal the csv of C20d.zip.
  2. C20dm rebuilt (C20d + the C19m shift): csv sha256 must equal the csv of C20dm.zip.
  3. For each passing use (--uses): LGBR -> slot at 03-21 UTC, T/U/V (ADD: 0.5 LGBr + 0.5 LGBh; REP: LGBh; RH and
     00 UTC stay LGBr), rebuilt as C25<u>d (on C20d) and C25<u>dm (+ the C19m shift), u = a (ADD) / r (REP).
  4. Sanity checks (columns, ids, rows, finite, RH in [0, 100]) and sha256 of every csv and zip; t75_build.json.

  python train/exp/t75/t75_build.py --out /kaggle/working/out --uses ADD,REP | none
"""
import argparse, glob, hashlib, json, os, sys, time, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "t63"), os.path.join(HERE, "..", "t29"), os.path.join(HERE, "..", "t58"),
                os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "..", "nb")]
MEMBERS_SHA = "4460ea4058f3e397c15ea26015a00e397bebbabe628c2dabec88a029368df9be"
ZOO66_SHA = "fa618eeea952076c2f2d29fc5ae74ec1e4598eec2c3be0d11aea7f8e13891b2e"
C20D_ZIP_SHA = "95290158cd5a0b93fe498d065218aff40a05a05db50a2dfe41ca573b7b24a790"
C20DM_ZIP_SHA = "b917e806674ab5be5c55331f9d5dee2da24be43185690ff2f442141728b94b96"
C20D_CSV_SHA = "16bc87623115fe60e0341837fe30f72a5f5564040c405da514e4cab3e9e04b42"
C20DM_CSV_SHA = "fa50f3cb2fc5371bdb8faca76835d56ab55b7d126b1f638ad9ec0a2337f8c4f5"
LAM = {"RH": -0.2534, "T": 0.0, "U": 0.0, "V": 0.1102}          # C19m (L110)
USES = {"ADD": ("a", 0.5), "REP": ("r", 1.0)}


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
    ap.add_argument("--uses", required=True)
    a = ap.parse_args()
    uses = [x for x in a.uses.split(",") if x and x != "none"]   # none: rebuild checks only
    assert set(uses) <= set(USES), uses
    t0 = time.time()
    OUT = os.path.abspath(a.out)
    os.makedirs(OUT, exist_ok=True)
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    import pandas as pd
    from common import VARS, hours, find, write_submission
    import bh_repro as R
    import t63_build as T63
    rep = {"uses": uses, "lam": LAM}
    dump = lambda: json.dump(rep, open(f"{OUT}/t75_build.json", "w"), indent=1, default=float)

    paths = {"members": one("t62_members.npz"), "zoo66": one("t66_zoo.npz"), "C20d": one("C20d.zip"),
             "C20dm": one("C20dm.zip")}
    want = {"members": MEMBERS_SHA, "zoo66": ZOO66_SHA, "C20d": C20D_ZIP_SHA, "C20dm": C20DM_ZIP_SHA}
    for k, p in paths.items():
        assert p and sha256(p) == want[k], f"{k} missing or wrong: {p}"
    rep["inputs"] = paths
    M = dict(np.load(paths["members"]))
    ZN = np.load(paths["zoo66"])["ZN"]
    sample = pd.read_csv(find("sample_submission.csv"))

    def read_zip(p, name):
        with zipfile.ZipFile(p) as z:
            assert z.namelist() == [f"{name}.csv"], z.namelist()
            raw = z.read(f"{name}.csv")
            with z.open(f"{name}.csv") as fh:
                return pd.read_csv(fh), hashlib.sha256(raw).hexdigest()

    c20_zip, s20 = read_zip(paths["C20d"], "C20d")
    c20m_zip, s20m = read_zip(paths["C20dm"], "C20dm")
    assert s20 == C20D_CSV_SHA and s20m == C20DM_CSV_SHA, (s20, s20m)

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

    # ---- 1. C20d rebuild
    M2 = dict(M)
    M2["ZOOA1"] = ZN
    P20, ts = T63.rebuild_c19(M2, R, hours)
    f = f"{OUT}/C20d_rebuilt.csv"
    write_submission(P20, ts, f)
    c20 = pd.read_csv(f)
    rep["C20d_rebuild"] = {"csv_sha256": sha256(f), "equals_zip_csv": sha256(f) == C20D_CSV_SHA,
                           "vs_zip": diff(c20, c20_zip)}
    os.remove(f)
    log("C20d rebuild", rep["C20d_rebuild"]["csv_sha256"], rep["C20d_rebuild"]["equals_zip_csv"])
    assert rep["C20d_rebuild"]["equals_zip_csv"]

    # ---- 2. C20dm rebuild (t74_build: D from the C19 members)
    hs = hours(ts)
    G = M["ZOOA1"].astype(np.float64) - M["SLOT"].astype(np.float64)
    Dm = np.stack([G[hs == hh].mean(0) for hh in range(0, 24, 3)])
    del G
    pos = {k: i for i, k in enumerate(ts)}
    parts = sample["id"].str.split("_", expand=True)
    ti = parts[0].map(pos).values.astype(int)
    Drow = Dm[hs[ti] // 3, parts[1].astype(int).values, parts[2].astype(int).values, :]

    def shifted(base_df):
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

    s20m_df, clip20 = shifted(c20)
    f = f"{OUT}/C20dm_rebuilt.csv"
    s20m_df.to_csv(f, index=False)
    rep["C20dm_rebuild"] = {"csv_sha256": sha256(f), "equals_zip_csv": sha256(f) == C20DM_CSV_SHA, "RH_clip": clip20}
    c20m = pd.read_csv(f)
    os.remove(f)
    log("C20dm rebuild", json.dumps(rep["C20dm_rebuild"]))
    assert rep["C20dm_rebuild"]["equals_zip_csv"]
    dump()

    # ---- 3. candidates
    zips = {}

    def emit(name, df, desc, extra=None):
        f = f"{OUT}/{name}.csv"
        df.to_csv(f, index=False)
        c = pd.read_csv(f)
        ck = checks(c)
        r = {"checks": ck, "vs_C20d": diff(c, c20), "vs_C20dm": diff(c, c20m),
             "means": {v: float(c[v].mean()) for v in VARS}, "sha256_csv": sha256(f), **(extra or {})}
        r["sanity_pass"] = all(v for k, v in ck.items() if k != "n_rows")
        if r["sanity_pass"]:
            zp_ = f"{OUT}/{name}.zip"
            with zipfile.ZipFile(zp_, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
                z.write(f, arcname=f"{name}.csv")
            r["sha256_zip"] = sha256(zp_)
        ref = "C20dm" if name.endswith("dm") else "C20d"
        mabs = r[f"vs_{ref}"]
        r["desc"] = desc + f"; mean |{name}-{ref}| " + ", ".join(f"{v} {mabs[v]['mean_abs']:.4f}" for v in VARS)
        open(f"{OUT}/{name}.txt", "w").write(f"{name}: {r['desc']} | sanity {r['sanity_pass']} | csv sha256 "
                                             f"{r['sha256_csv']} | zip sha256 {r.get('sha256_zip')}\n")
        os.remove(f)
        zips[name] = r
        log(name, "sanity", ck, "zip", r.get("sha256_zip"))

    def both(name, P, desc):
        P = P.copy()
        P[..., 0] = np.clip(P[..., 0], 0, 100)
        assert np.isfinite(P).all()
        f = f"{OUT}/{name}d_tmp.csv"
        write_submission(P, ts, f)
        cd = pd.read_csv(f)
        os.remove(f)
        emit(f"{name}d", cd, desc + " (on C20d)")
        sm, clip = shifted(cd)
        emit(f"{name}dm", sm, desc + " + the C19m shift (on C20dm)", {"RH_clip": clip})

    if uses:
        files = sorted(glob.glob("/kaggle/input/**/LGBh_full_*.npz", recursive=True))
        assert files, "no LGBh_full parts attached"
        LH = np.full(M["LGBR"].shape[:3] + (3,), np.nan, np.float32)
        seen = np.zeros(len(ts), int)
        for fz in files:
            z = np.load(fz)
            assert list(z["vars"]) == ["T", "U", "V"], (fz, z["vars"])
            for k, x in zip(z["t"].astype(str), z["P"]):
                i = pos[k]
                LH[i] = x.astype(np.float32)
                seen[i] += 1
        m03 = hs != 0
        assert (seen[m03] == 1).all() and (seen[~m03] == 0).all(), np.bincount(seen)
        assert np.isfinite(LH[m03]).all()
        rep["lgbh_files"] = files
        rep["lgbh_minus_lgbr_mean_abs_TUV"] = np.abs(LH[m03] - M["LGBR"][m03][..., 1:]).mean((0, 1, 2)).tolist()
        for u in uses:
            tag, share = USES[u]
            LG = M["LGBR"].astype(np.float32).copy()
            LG[m03, ..., 1:] = (1 - share) * LG[m03, ..., 1:] + share * LH[m03]
            M3 = dict(M2)
            M3["LGBR"] = LG
            P, ts3 = T63.rebuild_c19(M3, R, hours)
            assert (ts3 == ts).all()
            both(f"C25{tag}", P, f"C20d with the LGBr slot at 03-21 UTC (T/U/V) = "
                                 f"{'0.5 LGBr + 0.5 LGBh' if u == 'ADD' else 'LGBh'} (hour-local LightGBM, T75 {u})")
    rep["zips"] = zips
    rep["all_sanity_pass"] = all(r["sanity_pass"] for r in zips.values())
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("DONE", rep["minutes"], "min; all sanity", rep["all_sanity_pass"])
    assert rep["all_sanity_pass"]


if __name__ == "__main__":
    main()
