"""T86 build (private Kaggle CPU kernel bh-t86-build; odd/tasks/model-iteration.md T86, S41, S42; rules in
train/exp/t86/PREREG.md).  Never submits.

Inputs (sha256-checked): bh-t62-build t62_members.npz (scored-row SLOT, ZOOA1, LGBR, AR, H0, tte, coef, d_test) and
bh-t66-build v2 (add_tau10) t66_zoo.npz (ZN = the C20d zoo slot), C20d.zip, C20dm.zip; competition data (zoo refit).
  1. C20d rebuilt (t63 rebuild_c19 with ZOOA1 -> ZN): csv sha256 must equal the csv of C20d.zip.
     C20dm rebuilt (C20d + the C19m shift, lambda RH -0.2534, V +0.1102, D from the C19 members): csv sha256 must equal
     the csv of C20dm.zip (= train/exp/t66/out/bh-t66-build-add_tau10/out/C20dm.zip).
  2. zoo refit on all training days with t86_lib.member86: base / tau10 (checked against ZOOA1 / ZN at 03-21 UTC) and
     the variants of the requested candidates.
  3. per candidate name=key (key from bh-t86-val "build_cands": zoo items among a, b, s, or none; optional +k<m> clip):
       zoo at 03-21 UTC, RH/T channels = (5 ZOOA1' + DRY') / 6 RH-clipped (ZOOA1' = ZOOA1 unless a or s change the
       base members); 00 UTC rows and U/V = ZN; C20d assembly + gate; range clip of RH/T per pixel x hour if +k<m>
       (bounds = all training days);  C27z<name> (on C20d) and C27zm<name> (+ the C19m shift, RH re-clipped to the
       range bounds when +k<m>, RH to [0, 100]).
  4. sanity checks, U/V identical to C20d / C20dm, sha256 of csv and zip; t86_build.json, <name>.txt.

  python train/exp/t86/t86_build.py --out /kaggle/working/out --cands a=a,b=b,c=s+k0.5,abc=abs+k0.5
"""
import argparse, glob, hashlib, json, os, sys, time, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "t66"), os.path.join(HERE, "..", "t63"), os.path.join(HERE, "..", "t29"),
                os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "..", "nb")]
MEMBERS_SHA = "4460ea4058f3e397c15ea26015a00e397bebbabe628c2dabec88a029368df9be"
ZOO66_SHA = "fa618eeea952076c2f2d29fc5ae74ec1e4598eec2c3be0d11aea7f8e13891b2e"
C20D_ZIP_SHA = "95290158cd5a0b93fe498d065218aff40a05a05db50a2dfe41ca573b7b24a790"   # bh-t66-build-add_tau10
C20DM_ZIP_SHA = "b917e806674ab5be5c55331f9d5dee2da24be43185690ff2f442141728b94b96"
C20D_CSV_SHA = "16bc87623115fe60e0341837fe30f72a5f5564040c405da514e4cab3e9e04b42"
C20DM_CSV_SHA = "fa50f3cb2fc5371bdb8faca76835d56ab55b7d126b1f638ad9ec0a2337f8c4f5"
LAM = {"RH": -0.2534, "T": 0.0, "U": 0.0, "V": 0.1102}          # C19m (L110)
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])                         # t62_build.W_R19
KAPPA, D0 = 0.12, 1.5
GATE_VARS = (2, 3)
DESC = {"a": "local-linear hour terms (offset, offset^2, unpenalised) in the hour-local zoo fits",
        "b": "DRY_tau10 penalty scaled by n_eff(base)/n_eff(variant)",
        "s": "soft saturation of the zoo GFS inputs beyond the per-hour training p0.5/p99.5"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def one(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    return hits[0] if hits else None


def parse_key(key):
    z, _, k = key.partition("+k")
    return ("" if z == "none" else z), (float(k) if k else None)


def rebuild(M, ZA, wv, R, hours):
    """train/exp/t78/t78_build.rebuild (= t63_build.rebuild_c19 with the zoo ZA and rollout weights wv)."""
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
    return P, ts


def main():
    import t66_lib as D6
    import t86_lib as K
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cands", required=True, help="name=key,... (bh-t86-val build_cands) or none")
    a = ap.parse_args()
    cands = {} if a.cands == "none" else dict(x.split("=") for x in a.cands.split(","))
    for n, k in cands.items():
        it, m = parse_key(k)
        assert set(it) <= set("abs") and (m is None or m in (0.5, 1.0)) and (it or m is not None), (n, k)
    t0 = time.time()
    OUT = os.path.abspath(a.out)
    os.makedirs(OUT, exist_ok=True)
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    import pandas as pd
    from common import VARS, hours, find, write_submission
    import bh_repro as R
    import zoo
    rep = {"cands": cands, "lam": LAM}
    dump = lambda: json.dump(rep, open(f"{OUT}/t86_build.json", "w"), indent=1, default=float)

    # ---- inputs
    paths = {"members": one("t62_members.npz"), "zoo66": one("t66_zoo.npz"), "C20d": one("C20d.zip"),
             "C20dm": one("C20dm.zip")}
    want = {"members": MEMBERS_SHA, "zoo66": ZOO66_SHA, "C20d": C20D_ZIP_SHA, "C20dm": C20DM_ZIP_SHA}
    for k, p in paths.items():
        assert p and sha256(p) == want[k], f"{k} missing or wrong: {p}"
    rep["inputs"] = paths
    M = dict(np.load(paths["members"]))
    ZN = np.load(paths["zoo66"])["ZN"]
    ZA = M["ZOOA1"]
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

    # ---- 1. C20d / C20dm rebuilds
    P20, ts = rebuild(M, ZN, W_R19, R, hours)
    f = f"{OUT}/_tmp.csv"
    write_submission(P20, ts, f)
    c20 = pd.read_csv(f)
    rep["C20d_rebuild"] = {"csv_sha256": sha256(f), "equals_zip_csv": sha256(f) == C20D_CSV_SHA,
                           "max_abs_vs_zip": {v: x["max_abs"] for v, x in diff(c20, c20_zip).items()}}
    os.remove(f)
    del P20
    log("C20d rebuild", json.dumps(rep["C20d_rebuild"]))
    assert rep["C20d_rebuild"]["equals_zip_csv"]
    hs = hours(ts)
    G = M["ZOOA1"].astype(np.float64) - M["SLOT"].astype(np.float64)
    Dm = np.stack([G[hs == hh].mean(0) for hh in range(0, 24, 3)])
    del G
    pos = {k: i for i, k in enumerate(ts)}
    parts = sample["id"].str.split("_", expand=True)
    ti = parts[0].map(pos).values
    assert not np.isnan(ti.astype(float)).any()
    ti = ti.astype(int)
    rb, rr, cc = hs[ti] // 3, parts[1].astype(int).values, parts[2].astype(int).values
    Drow = Dm[rb, rr, cc, :]

    def shifted(base_df, rh_bounds=None):
        """t66_build.shifted (base + lam_v D_v, rounded to 3 decimals, RH clipped afterwards); rh_bounds = per-row
        (lo, hi) applied to RH after the shift and before the rounding."""
        sub = pd.DataFrame({"id": sample["id"]})
        clip, rclip = 0, 0
        for k, v in enumerate(VARS):
            x = base_df[v].to_numpy(np.float64)
            x = x + LAM[v] * Drow[:, k] if LAM[v] != 0 else x.copy()
            if v == "RH" and rh_bounds is not None:
                y = np.minimum(np.maximum(x, rh_bounds[0]), rh_bounds[1])
                rclip = int((y != x).sum())
                x = y
            x = np.round(x, 3)
            if v == "RH":
                clip = int(((x < 0) | (x > 100)).sum())
                x = np.clip(x, 0, 100)
            sub[v] = x
        return sub, clip, rclip

    s20m_df, clip20, _ = shifted(c20)
    s20m_df.to_csv(f, index=False)
    rep["C20dm_rebuild"] = {"csv_sha256": sha256(f), "equals_zip_csv": sha256(f) == C20DM_CSV_SHA, "RH_clip": clip20}
    c20m = pd.read_csv(f)
    os.remove(f)
    del s20m_df
    log("C20dm rebuild", json.dumps(rep["C20dm_rebuild"]))
    assert rep["C20dm_rebuild"]["equals_zip_csv"]
    dump()
    if not cands:
        rep["minutes"] = round((time.time() - t0) / 60, 2)
        dump()
        log("DONE (rebuild checks only)")
        return

    # ---- 2. zoo refit on all training days
    tz = time.time()
    ctx = zoo.Context()
    tri, pri = ctx.rows("full")
    assert (ctx.t[pri] == M["tte"]).all()
    msc = hours(ctx.t[pri]) % 3 == 0
    assert (ctx.t[pri][msc] == ts).all()
    m03 = hs != 0
    want_names = {"base", "tau10"}
    for k in cands.values():
        it, _ = parse_key(k)
        if it:
            want_names |= set(K.names_for(set(it)))
    mem = {n: {} for n in D6.Z5}
    rep["zoo_refit"] = {"names": sorted(want_names), "seconds": {}, "info": {}}
    for n in D6.Z5:
        t1 = time.time()
        sig = zoo.ZOO[n].get("sig")
        names = sorted({K.alias(k, sig) for k in want_names})
        o, _, info = K.member86(ctx, tri, pri, names, **zoo.ZOO[n])
        for k in want_names:
            mem[n][k] = o[K.alias(k, sig)][msc][m03]
        del o
        rep["zoo_refit"]["seconds"][n] = round(time.time() - t1, 1)
        rep["zoo_refit"]["info"][n] = info
        log(f"member86 {n} {names} {rep['zoo_refit']['seconds'][n]} s")
    bounds = K.range_bounds(ctx.d["Ytr"], hours(ctx.d["ttr"]), np.arange(ctx.ntr))
    del ctx
    zb = D6.mean_members([mem[n]["base"] for n in D6.Z5])
    z10 = D6.clip_rh((np.float32(5) * ZA[m03] + D6.mean_members([mem[n]["tau10"] for n in D6.Z5])) / np.float32(6))
    rep["zoo_refit"]["base_vs_ZOOA1_03_21_max_abs"] = np.abs(zb - ZA[m03]).max((0, 1, 2)).tolist()
    rep["zoo_refit"]["tau10_add_vs_ZN_03_21_max_abs"] = np.abs(z10 - ZN[m03]).max((0, 1, 2)).tolist()
    rep["zoo_refit"]["minutes"] = round((time.time() - tz) / 60, 2)
    log("zoo refit", json.dumps({k: v for k, v in rep["zoo_refit"].items() if k != "info"}))
    assert max(rep["zoo_refit"]["base_vs_ZOOA1_03_21_max_abs"]) < 1e-2, rep["zoo_refit"]
    assert max(rep["zoo_refit"]["tau10_add_vs_ZN_03_21_max_abs"]) < 1e-2, rep["zoo_refit"]
    del zb, z10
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
        log(name, "sanity", ck, "zip", r.get("sha256_zip"))
        rep["zips"] = zips
        dump()

    for name, key in cands.items():
        it, m = parse_key(key)
        parts_d = [DESC[x] for x in it]
        ZNs = ZN
        extra = {"key": key}
        if it:
            bn, dn = K.names_for(set(it))
            ZAs = ZA[m03] if bn == "base" else D6.mean_members([mem[n][bn] for n in D6.Z5])
            DX = D6.mean_members([mem[n][dn] for n in D6.Z5])
            Zc = D6.clip_rh((np.float32(5) * ZAs + DX) / np.float32(6))
            ZNs = ZN.copy()
            ZNs[m03, ..., :2] = Zc[..., :2]
            dz = ZNs[m03][..., :2] - ZN[m03][..., :2]
            extra["zoo_RH_T_change_03_21"] = {"mean": dz.mean((0, 1, 2)).tolist(),
                                              "mean_abs": np.abs(dz).mean((0, 1, 2)).tolist()}
            del Zc, dz
        P, ts2 = rebuild(M, ZNs, W_R19, R, hours)
        assert (ts2 == ts).all()
        rh_b = None
        if m is not None:
            Pc = K.range_clip(P, hs, bounds, m)
            extra["range_clip_frac_RH_T"] = (Pc[..., :2] != P[..., :2]).mean((0, 1, 2)).tolist()
            P = Pc
            mn, mx, sd = bounds
            rh_b = ((mn[rb, rr, cc, 0] - m * sd[rb, rr, cc, 0]).astype(np.float32).astype(np.float64),
                    (mx[rb, rr, cc, 0] + m * sd[rb, rr, cc, 0]).astype(np.float32).astype(np.float64))
            parts_d.append(f"RH/T clipped per pixel x hour to [train min - {m} sd, train max + {m} sd]")
        f = f"{OUT}/_cand.csv"
        write_submission(P, ts, f)
        del P
        c = pd.read_csv(f)
        os.remove(f)
        desc = "; ".join(parts_d) + " (T86, RH/T only)"
        emit(f"C27z{name}", c, c20, "C20d", f"C20d with {desc}; U and V as C20d", extra)
        sm, clip, rclip = shifted(c, rh_b)
        emit(f"C27zm{name}", sm, c20m, "C20dm",
             f"C20dm with {desc} (C27z{name} + the C19m shift, lambda RH -0.2534, V +0.1102"
             + (", RH re-clipped to the range bounds" if m is not None else "") + "; RH clipped); U and V as C20dm",
             {**extra, "RH_clip": clip, "RH_range_reclip": rclip})
        del c, sm
    rep["all_sanity_pass"] = all(r["sanity_pass"] for r in zips.values())
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("DONE", rep["minutes"], "min; all sanity", rep["all_sanity_pass"])
    assert rep["all_sanity_pass"]


if __name__ == "__main__":
    main()
