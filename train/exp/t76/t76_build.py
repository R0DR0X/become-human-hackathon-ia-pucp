"""T76 build (private Kaggle CPU kernel bh-t76-build; odd/tasks/model-iteration.md T76, S37; rules in
train/exp/t76/PREREG.md).  Runs only if bh-t76-eval passed the build rule.  Never submits (the parent submits).

Inputs (private kernel outputs attached as sources, all sha256-checked):
  bh-t62-build  C19.zip, t62_members.npz (scored-row SLOT, ZOOA1, LGBR, AR, H0, tte, coef, d_test)
  bh-t66-build  (v2, add_tau10) C20d.zip, C20dm.zip, t66_zoo.npz (ZN = the C20d zoo slot)
  bh-t52-da     T52Da_full_s{0,1,2}        bh-t71-d  T71D_full_s{0,1,2}        bh-t76-eval  t76_eval.json (W*)
1. C19, C20d, C20dm rebuilt with the T71 code path (build_c19 / shifted); csv sha256 must equal the zips' csvs.
2. ENS = 2 SLOT - DA3 (float64, as T71); D3 = mean of the 3 D seeds.  Generic 6-member assembly on
   [ENS, DA3, D3, ZN, LGBR, AR] + H0 (C19 alphas) + the generalised U/V gate.  At the C20d weights it must reproduce
   C20d within max |diff| <= 0.002.
3. C24 = generic assembly at W*;  C24m = C24 + the C19m shift (lambda RH -0.2534, V +0.1102, D from the C19 members).
4. Sanity checks, csv/zip sha256, mean |diff| vs C20d / C20dm.

  python train/exp/t76/t76_build.py --out /kaggle/working/out
"""
import argparse, glob, hashlib, json, os, sys, time, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "..", "nb")]
import t76_lib as T

C19_ZIP_SHA = "9852fa6e7d7ce705e134c75bc7bb30bff15b0a6ad57cac500f85fbfcc64c0734"
C19_CSV_SHA = "b84a3320d86f3f45b5cf83353360bdc8c0cfeada3c29406947a14882b46c96f5"
MEMBERS_SHA = "4460ea4058f3e397c15ea26015a00e397bebbabe628c2dabec88a029368df9be"
C20D_ZIP_SHA = "95290158cd5a0b93fe498d065218aff40a05a05db50a2dfe41ca573b7b24a790"
C20D_CSV_SHA = "16bc87623115fe60e0341837fe30f72a5f5564040c405da514e4cab3e9e04b42"
C20DM_ZIP_SHA = "b917e806674ab5be5c55331f9d5dee2da24be43185690ff2f442141728b94b96"
C20DM_CSV_SHA = "fa50f3cb2fc5371bdb8faca76835d56ab55b7d126b1f638ad9ec0a2337f8c4f5"
ZOO66_SHA = "fa618eeea952076c2f2d29fc5ae74ec1e4598eec2c3be0d11aea7f8e13891b2e"
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])
LAM = {"RH": -0.2534, "T": 0.0, "U": 0.0, "V": 0.1102}   # C19m (T63, L110)
GENERIC_TOL = 0.002
SHA_IN = json.load(open(os.path.join(HERE, "t76_inputs_sha256.json")))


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
    """Copy of train/exp/t71/t71_build.build_c19 (C19 assembly + U/V gate with the slot and zoo as arguments)."""
    tte = M["tte"]
    sc = hours(tte) % 3 == 0
    ts = tte[sc]
    hs = hours(ts)
    coef = M["coef"]
    alpha = coef[0, :, 3]
    Cr19 = rollout_coef(coef, W_R19)
    P = R.assemble_coef([SLOT, ZA, M["LGBR"], M["AR"]], Cr19, M["H0"], ts)
    days = np.array([s[:8] for s in ts])
    ted = sorted(set(np.array([s[:8] for s in tte])))
    dayi = {x: i for i, x in enumerate(ted)}
    drow = np.array([dayi[x] for x in days])
    dte = M["d_test"]
    assert len(dte) == len(ted), (len(dte), len(ted))
    delta_day = T.KAPPA * np.maximum(0.0, dte - T.D0)
    shift = np.zeros((len(ts), 4))
    for b, hh in enumerate(range(0, 24, 3)):
        m = hs == hh
        for v in T.GATE_VARS:
            w0 = Cr19[b, v, 0] / (1 - alpha[v]) if b == 0 else Cr19[b, v, 0]
            s = np.minimum(delta_day[drow[m]], w0)
            shift[m, v] = s * ((1 - alpha[v]) if b == 0 else 1.0)
    G = ZA - SLOT
    for v in T.GATE_VARS:
        P[..., v] += (shift[:, v][:, None, None] * G[..., v]).astype(np.float32)
    assert np.isfinite(P).all()
    return P, ts, drow, delta_day, Cr19


def build_generic(M, Ps, W, R, hours, ts, drow, delta_day):
    """6-member assembly with per-variable weights W (4, 6) at every scored hour, the C19 00 UTC model and alphas,
    then the generalised U/V gate (t76_lib.gate6 logic on the test rows)."""
    alpha = M["coef"][0, :, 3]
    Cf = np.zeros((8, 4, 7))
    for v in range(4):
        Cf[1:, v, :6] = W[v]
        Cf[0, v, :6] = (1 - alpha[v]) * W[v]
        Cf[0, v, 6] = alpha[v]
    P = R.assemble_coef(Ps, Cf, M["H0"], ts)
    hs = hours(ts)
    P = T.gate6(P, Ps, np.asarray(W), alpha, hs, delta_day[drow])
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    assert np.isfinite(P).all()
    return P


def main():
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
    rep = {"lam_C19m": LAM}
    dump = lambda: json.dump(rep, open(f"{OUT}/t76_build.json", "w"), indent=1, default=float)

    # ---- inputs, all checked before any work
    ev = one("t76_eval.json")
    assert ev, "t76_eval.json (bh-t76-eval) missing"
    E = json.load(open(ev))
    assert E["report"]["verdict"]["build"], E["report"]["verdict"]
    Wst = np.array(E["report"]["W_star"], np.float64)
    assert Wst.shape == (4, 6) and (Wst >= 0).all() and np.allclose(Wst.sum(1), 1, atol=1e-9), Wst
    rep["eval"] = {"file": ev, "sha256": sha256(ev), "verdict": E["report"]["verdict"], "W_star": Wst.tolist()}
    zp, mp, z20, zdm, z66 = (one("C19.zip"), one("t62_members.npz"), one("C20d.zip"), one("C20dm.zip"),
                             one("t66_zoo.npz"))
    for p, s, n in ((zp, C19_ZIP_SHA, "C19.zip"), (mp, MEMBERS_SHA, "t62_members.npz"), (z20, C20D_ZIP_SHA, "C20d.zip"),
                    (zdm, C20DM_ZIP_SHA, "C20dm.zip"), (z66, ZOO66_SHA, "t66_zoo.npz")):
        assert p and sha256(p) == s, f"{n} missing or wrong: {p}"
    rep["inputs"] = {"C19_zip": zp, "members": mp, "C20d_zip": z20, "C20dm_zip": zdm, "t66_zoo": z66}
    da_files, d_files = [], []
    for grp, lst in (("da_full", da_files), ("d_full", d_files)):
        for n, s in SHA_IN[grp].items():
            f = one(n)
            assert f and sha256(f) == s, f"{n} missing or wrong: {f}"
            lst.append(f)
        rep["inputs"][grp] = lst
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

    c19, c20d, c20dm = read_zip(zp, "C19.csv"), read_zip(z20, "C20d.csv"), read_zip(zdm, "C20dm.csv")
    log("inputs ok; W*", Wst.round(4).tolist())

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

    # ---- 1. C19, C20d, C20dm rebuilds (T71 code path)
    P19, ts, drow, delta_day, Cr19 = build_c19(M, M["SLOT"], M["ZOOA1"], R, hours)
    assert (Z66["tte_scored"] == ts).all() and ZN.shape == M["ZOOA1"].shape
    f = csv_of(P19, ts, "C19_rebuilt")
    rep["C19_rebuild"] = {"csv_sha256": sha256(f), "equals_zip_csv": sha256(f) == C19_CSV_SHA}
    os.remove(f)
    del P19
    assert rep["C19_rebuild"]["equals_zip_csv"], rep["C19_rebuild"]
    # the C19 coefficients must be the C20d prior W0 (slot = ens + Da) at every scored hour
    alpha = M["coef"][0, :, 3]
    for v in range(4):
        w5 = np.r_[T.W0[v, 0] + T.W0[v, 1], T.W0[v, 3:]]
        for b in range(8):
            got = Cr19[b, v, :4] / ((1 - alpha[v]) if b == 0 else 1.0)
            assert np.allclose(got, w5, atol=1e-9), (b, v, got, w5)
    rep["alpha"] = alpha.tolist()

    P20, _, _, _, _ = build_c19(M, M["SLOT"], ZN, R, hours)
    f = csv_of(P20, ts, "C20d_rebuilt")
    del P20
    rb20 = pd.read_csv(f)
    rep["C20d_rebuild"] = {"csv_sha256": sha256(f), "equals_zip_csv": sha256(f) == C20D_CSV_SHA,
                           "equals_t66_csv": sha256(f) == C20D_CSV_SHA}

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
        """Copy of train/exp/t66/t66_build.shifted: base + lam_v D_v, rounded, RH clipped."""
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

    s20m, clip20 = shifted(rb20)
    os.remove(f)
    fm = f"{OUT}/C20dm_rebuilt.csv"
    s20m.to_csv(fm, index=False)
    rep["C20dm_rebuild"] = {"csv_sha256": sha256(fm), "equals_zip_csv": sha256(fm) == C20DM_CSV_SHA, "RH_clip": clip20}
    os.remove(fm)
    del s20m
    log("rebuilds", json.dumps({k: rep[k] for k in ("C19_rebuild", "C20d_rebuild", "C20dm_rebuild")}))
    assert rep["C20d_rebuild"]["equals_zip_csv"] and rep["C20dm_rebuild"]["equals_zip_csv"], rep
    dump()

    # ---- 2. members of the generic assembly
    seeds = [np.load(f).astype(np.float32) for f in da_files]
    for x in seeds:
        assert x.shape == M["SLOT"].shape and np.isfinite(x).all(), x.shape
    DA3 = np.mean(seeds, axis=0)                                          # as t62_build / t71_build
    ENS = 2.0 * M["SLOT"].astype(np.float64) - DA3.astype(np.float64)
    resid = float(np.abs((0.5 * ENS + 0.5 * DA3).astype(np.float32) - M["SLOT"]).max())
    assert np.isfinite(ENS).all() and resid < 1e-3, resid
    dd = [np.load(f).astype(np.float32) for f in d_files]
    for x in dd:
        assert x.shape == M["SLOT"].shape and np.isfinite(x).all(), x.shape
    D3 = np.mean(dd, axis=0)
    D3[..., 0] = np.clip(D3[..., 0], 0, 100)
    del seeds, dd
    Ps = [ENS.astype(np.float32), DA3, D3, ZN, M["LGBR"], M["AR"]]
    del ENS
    rep["members"] = {"ens_recovery_max_abs_slot_residual": resid,
                      "D3_minus_DA3_mean_abs": np.abs(D3 - DA3).mean((0, 1, 2)).tolist()}

    # generic path at W0 must reproduce C20d
    Pg = build_generic(M, Ps, T.W0, R, hours, ts, drow, delta_day)
    f = csv_of(Pg, ts, "C20d_generic")
    del Pg
    gd = diff(pd.read_csv(f), c20d)
    os.remove(f)
    gmax = max(x["max_abs"] for x in gd.values())
    rep["generic_W0_vs_C20d"] = {"diff": gd, "max_abs": gmax, "tol": GENERIC_TOL, "pass": gmax <= GENERIC_TOL}
    log("generic at W0 vs C20d", json.dumps(rep["generic_W0_vs_C20d"]))
    assert rep["generic_W0_vs_C20d"]["pass"], rep["generic_W0_vs_C20d"]
    dump()

    zips = {}

    def emit(name, f, desc, ref, ref_name, extra=None):
        c = pd.read_csv(f)
        ck = checks(c)
        r = {"checks": ck, "sanity_pass": all(v for k, v in ck.items() if k != "n_rows"), "sha256_csv": sha256(f),
             "means": {v: float(c[v].mean()) for v in VARS}, f"vs_{ref_name}": diff(c, ref), **(extra or {})}
        if r["sanity_pass"]:
            zp_ = f"{OUT}/{name}.zip"
            with zipfile.ZipFile(zp_, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
                z.write(f, arcname=f"{name}.csv")
            r["sha256_zip"] = sha256(zp_)
        mabs = r[f"vs_{ref_name}"]
        r["desc"] = desc + f"; mean |{name} - {ref_name}| " + ", ".join(f"{v} {mabs[v]['mean_abs']:.4f}" for v in VARS)
        open(f"{OUT}/{name}.txt", "w").write(f"{name}: {r['desc']} | sanity {r['sanity_pass']} | csv sha256 "
                                             f"{r['sha256_csv']} | zip sha256 {r.get('sha256_zip')}\n")
        os.remove(f)
        zips[name] = r
        log(name, "sanity", r["sanity_pass"], "zip", r.get("sha256_zip"), json.dumps(mabs))
        return c

    wdesc = "; ".join(f"{v} " + " ".join(f"{n} {x:.3f}" for n, x in zip(T.NAMES, Wst[k])) for k, v in enumerate(VARS))
    P24 = build_generic(M, Ps, Wst, R, hours, ts, drow, delta_day)
    f24 = csv_of(P24, ts, "C24")
    del P24
    c24 = emit("C24", f24, f"C20d with the T76 V1-fitted per-variable weights on [ens20, Da3, D3, zoo(a1+add_tau10), "
                           f"LGBr, rollout] ({wdesc}); 00 UTC model and alphas as C19; generalised U/V gate", c20d, "C20d")
    s24m, clip24 = shifted(c24)
    f24m = f"{OUT}/C24m.csv"
    s24m.to_csv(f24m, index=False)
    del s24m
    emit("C24m", f24m, f"C24 + the C19m shift (lambda RH -0.2534, V +0.1102, D from the C19 members); RH clipped "
                       f"{clip24} values", c20dm, "C20dm", {"RH_clip": clip24})
    rep["zips"] = zips
    rep["all_sanity_pass"] = all(r["sanity_pass"] for r in zips.values())
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("DONE", rep["minutes"], "min; sanity", rep["all_sanity_pass"])
    sys.exit(0 if rep["all_sanity_pass"] else 1)


if __name__ == "__main__":
    main()
