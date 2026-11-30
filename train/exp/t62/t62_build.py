"""T62 build (private Kaggle CPU kernel bh-t62-build; odd/tasks/model-iteration.md T62, S32): C19 = C18r with three
pre-registered changes (no tuning), plus the C18r rebuild checked against train/exp/t60/out/bh-t60-build/out/C18r.zip.
Never submits (the parent submits).

Pipeline = train/exp/t60/t60_build.py: the code cells of train/submission_notebook.ipynb (TARGET C17b, predict mode) up
to the assembly cell -> ENS, ZOO5, LGBR, h00_model, C17 coef; DA = mean of the 3 full-data Da (bh-t52-da);
SLOT = 0.5 ENS + 0.5 DA; AR = t58_lib.ar_member on fold "full" (T58 rollout).
  C18r = assemble_coef([SLOT, ZOO5, LGBR, AR], Cr(w_R RH/T 0.15, U/V 0.10), H0)             (check vs C18r.zip)
  C19  = assemble_coef([SLOT, ZOOA1, LGBR, AR], Cr(w_R RH 0.15, T 0.15, U 0, V 0.10), H0) + U/V distance gate
    (1) rollout weight for U = 0: U gets the C18a coefficients (its share returned proportionally to the other slots)
    (2) ZOOA1 = zoo5 with the 4 hour-local members (HLc5, HLd_tau30, HLg_lag6, HLf_lag0) refitted at 03..21 UTC by
        train/exp/t43/zoo43.member43 mode a1 (non-circular |hour - h|, 00 UTC rows excluded from the fits) on all
        training rows; GLtau30 = the t29 member (zoo5 keeps it, as T43a a1); 00 UTC rows = notebook ZOO5 (T43a keeps
        the t29 00 UTC predictions).  Same float32 member order and RH clip as zoo5_full.zoo5.
        Built-in check: at 09/12/15 UTC a1 == t29, so ZOOA1 must equal the notebook ZOO5 there.
    (3) T54b gate on U and V: per test day d = Mahalanobis distance of the day's domain-mean interpolated GFS (U, V)
        from all training days; w_slot = w0_slot - min(w0_slot, kappa * max(0, d - D0)), zoo takes the difference
        (kappa 0.12, D0 1.5; at 00 UTC scaled by 1 - alpha as t54_lib.gate_coef).  d checked vs T54's d_test.
Outputs: <out>/C19.zip (arcname C19.csv), C19.json, C19.txt, t62_build.json, t62_members.npz (scored-row members).

  python train/exp/t62/t62_build.py --out /kaggle/working/out
"""
import argparse, glob, hashlib, json, os, sys, time, traceback, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T58 = os.path.join(HERE, "..", "t58")
C18R_ZIP_SHA = "f72019a6c1fa4032f89e26aa02434fb33a034676032bc3b2067b2db09c8f11a8"
C18R_CSV_SHA = "ed11ed116eea22bcc3baa22c6fa3acd908b7cfa883eb76d54c2dcad73f652849"
DA_SEEDS = (0, 1, 2)
W_R18 = {"RH_T": 0.15, "U_V": 0.10}
W_R19 = np.array([0.15, 0.15, 0.0, 0.10])          # per variable RH, T, U, V
KAPPA, D0 = 0.12, 1.5
GATE_VARS = (2, 3)
HL4 = ["HLc5", "HLd_tau30", "HLg_lag6", "HLf_lag0"]
Z5 = ["HLc5", "HLd_tau30", "HLg_lag6", "GLtau30", "HLf_lag0"]
ASSEMBLY_CELL = 'if TARGET == "C17b":\n    H0 = R.predict_h00('
DESC = ("C18r with (1) rollout weight for U = 0 (RH/T 0.15, V 0.10 kept), (2) the non-circular zoo5 without the 00 UTC "
        "rows in the 03-21 UTC fits (T43a a1), (3) the T54b U/V distance gate w_slot = w0 - 0.12 max(0, d - 1.5) "
        "toward zoo5; all pre-registered, no tuning")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def one(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    return hits[0] if hits else None


def run_notebook_until_assembly(nb_path):
    nb = json.load(open(nb_path))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    cut = [i for i, s in enumerate(cells) if s.startswith(ASSEMBLY_CELL)]
    assert len(cut) == 1, cut
    ns = {"__name__": "__main__"}
    for i, src in enumerate(cells[:cut[0]]):
        t = time.time()
        print(f"### notebook code cell {i}", flush=True)
        exec(compile(src, f"<notebook cell {i}>", "exec"), ns)
        print(f"### cell {i} done in {(time.time() - t) / 60:.1f} min", flush=True)
    return ns


def diff(a, b, VARS):
    return {v: {"max_abs": float(np.abs(a[v].values - b[v].values).max()),
                "mean_abs": float(np.abs(a[v].values - b[v].values).mean())} for v in VARS}


def rollout_coef(coef, wv):
    """(8, 4, 5) on [SLOT, zoo, LGBr, AR, h00]: rollout weight wv[v] taken proportionally from the other slots."""
    alpha = coef[0, :, 3]
    Cr = np.zeros((8, 4, 5))
    for v in range(4):
        Cr[:, v, :3] = (1 - wv[v]) * coef[:, v, :3]
        Cr[1:, v, 3] = wv[v]
        Cr[0, v, 3] = wv[v] * (1 - alpha[v])
        Cr[:, v, 4] = coef[:, v, 3]
    assert np.allclose(Cr[1:, :, :4].sum(2), 1) and np.allclose(Cr[0].sum(1), 1)
    return Cr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    OUT = os.path.abspath(a.out)
    os.makedirs(OUT, exist_ok=True)
    os.environ.update(BH_MODE="predict", BH_TARGET="C17b", BH_SMOKE="0")
    os.environ.setdefault("BH_OUT", "/kaggle/working/nbout")
    rep = {"w_R_C18r": W_R18, "w_R_C19": W_R19.tolist(), "kappa": KAPPA, "D0": D0}
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)
    dump = lambda: json.dump(rep, open(f"{OUT}/t62_build.json", "w"), indent=1, default=float)

    # ---- inputs checked before the long notebook part
    da_files = [one(f"T52Da_full_s{s}_test_scored.npy") for s in DA_SEEDS]
    assert all(da_files), f"missing Da outputs: {da_files}"
    rep["da"] = {}
    for s, f in zip(DA_SEEDS, da_files):
        j = json.load(open(f.replace("_test_scored.npy", ".json")))
        assert j["args"]["split"] == "full" and j["args"]["single_head"] and j["args"]["seed"] == s, j["args"]
        rep["da"][f"s{s}"] = {"file": f, "sha256": sha256(f)}
    ref_zip = one("C18r.zip")
    assert ref_zip and sha256(ref_zip) == C18R_ZIP_SHA, f"C18r.zip missing or wrong: {ref_zip}"
    rep["c18r_reference"] = ref_zip
    d_t54 = np.array(json.load(open(os.path.join(HERE, "t54_dtest.json")))["U_V_d_test"])

    nb = os.path.join("/kaggle/working/bh", "train", "submission_notebook.ipynb")
    ns = run_notebook_until_assembly(nb)
    Rn, ENS, ZOO5, LGBR, C17 = ns["R"], ns["ENS"], ns["ZOO5"], ns["LGBR"], ns["C17"]
    sys.path[:0] = [T58, os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t29"),
                    os.path.join(HERE, "..", "t25"), os.path.join(HERE, "..", "t43")]
    from common import write_submission, hours, find, VARS
    import pandas as pd
    d = ns["d"]
    tte = d["tte"]
    hte = hours(tte)
    sc = hte % 3 == 0
    log("notebook part done")

    seeds = [np.load(f).astype(np.float32) for f in da_files]
    for x in seeds:
        assert x.shape == (int(sc.sum()), 70, 35, 4) and np.isfinite(x).all(), x.shape
    Dm = np.mean(seeds, axis=0)
    del seeds
    DA = np.full_like(ENS, np.nan)
    DA[sc] = Dm
    del Dm
    H0 = Rn.predict_h00(ns["h00_model"], d)
    coef = np.asarray(C17["coef"], np.float64)
    assert coef.shape == (8, 4, 4)
    alpha = coef[0, :, 3]
    rep["coef_C17b"] = coef.tolist()
    SLOT = (0.5 * ENS + 0.5 * DA).astype(np.float32)
    del DA

    sample = pd.read_csv(find("sample_submission.csv"))
    with zipfile.ZipFile(ref_zip) as z:
        assert z.namelist() == ["C18r.csv"], z.namelist()
        with z.open("C18r.csv") as fh:
            ref = pd.read_csv(fh)

    def checks(c):
        num = c[VARS].to_numpy()
        return {"columns": list(c.columns) == list(sample.columns), "rows": len(c) == len(sample),
                "ids": bool(len(c) == len(sample) and (c["id"].values == sample["id"].values).all()),
                "finite": bool(np.isfinite(num).all()), "no_nan": not c.isna().any().any(),
                "RH_in_0_100": bool(c["RH"].between(0, 100).all()), "n_rows": int(len(c))}

    # ---- AR (T58 rollout on the test period), as t60_build.py
    import t58_lib as T
    import t54_lib as A
    import zoo
    import h00 as H
    ta = time.time()
    ctx = zoo.Context()
    assert (ctx.t[ctx.ntr:] == tte).all() and len(ctx.t) - ctx.ntr == len(tte)
    Xg = ctx.G[:ctx.ntr].reshape(ctx.ntr, 70, 35, 4)
    li = ctx.lag_rows(A.AR_LAGS)
    B, out, info = T.ar_member(ctx, ctx.d, Xg, "full", ns["h00_model"], li, H)
    Par, nfill = T.ar_fields(B, out, tte[sc], ZOO5[sc])
    Par[..., 0] = np.clip(Par[..., 0], 0, 100)
    assert np.isfinite(Par).all()
    AR = np.full_like(ENS, np.nan)
    AR[sc] = Par
    del Xg, B, out, Par
    info["scored_rows_filled_with_zoo5"] = nfill
    info["seconds"] = round(time.time() - ta, 1)
    info.pop("inner_days", None)
    rep["R"] = info
    log("R test:", json.dumps(info, default=float))

    # ---- C18r rebuild, checked against C18r.zip
    Cr18 = np.zeros((8, 4, 5))
    for g, vs in T.GROUPS.items():
        for v in vs:
            Cr18[:, v, :3] = (1 - W_R18[g]) * coef[:, v, :3]
            Cr18[1:, v, 3] = W_R18[g]
            Cr18[0, v, 3] = W_R18[g] * (1 - alpha[v])
            Cr18[:, v, 4] = coef[:, v, 3]
    assert np.allclose(Cr18, rollout_coef(coef, np.array([0.15, 0.15, 0.10, 0.10])))
    P18r = Rn.assemble_coef([SLOT, ZOO5, LGBR, AR], Cr18, H0, tte)
    f18 = f"{OUT}/C18r_rebuilt.csv"
    write_submission(P18r, tte, f18)
    c18 = pd.read_csv(f18)
    rep["checks_C18r_rebuilt"] = checks(c18)
    rep["C18r_rebuilt_vs_C18r_zip"] = diff(c18, ref, VARS)
    rep["C18r_rebuilt_csv_sha256"] = sha256(f18)
    rep["C18r_rebuilt_equals_zip_csv"] = rep["C18r_rebuilt_csv_sha256"] == C18R_CSV_SHA
    log("C18r rebuilt vs C18r.zip:", json.dumps(rep["C18r_rebuilt_vs_C18r_zip"]), "csv identical:",
        rep["C18r_rebuilt_equals_zip_csv"])
    dump()

    # ---- (2) zoo5 a1 (T43a): 4 hour-local members refitted at 03..21 UTC, GLtau30 = t29 member
    import zoo43
    tz = time.time()
    tri, pri = ctx.rows("full")
    assert (ctx.t[pri] == tte).all()
    Ms, secs = {}, {}
    for n in HL4:
        t1 = time.time()
        R_, _ = zoo43.member43(ctx, tri, pri, ("a1",), **zoo.ZOO[n])
        Ms[n] = R_["a1"]
        secs[n] = round(time.time() - t1, 1)
        log(f"zoo a1 {n} {secs[n]} s")
    t1 = time.time()
    Ms["GLtau30"] = zoo.member(ctx, tri, pri, **zoo.ZOO["GLtau30"])
    secs["GLtau30"] = round(time.time() - t1, 1)
    m03 = sc & (hte != 0)
    ZA = ZOO5.copy()
    Z = sum(Ms[k][m03].astype(np.float32) for k in Z5) / np.float32(5)
    Z[..., 0] = np.clip(Z[..., 0], 0, 100)
    ZA[m03] = Z
    del Z, Ms
    assert np.isfinite(ZA[sc]).all()
    chk = np.isin(hte, (9, 12, 15))
    rep["zooa1"] = {"seconds": secs, "minutes": round((time.time() - tz) / 60, 2),
                    "check_09_12_15_max_abs_vs_ZOO5": np.abs(ZA[chk] - ZOO5[chk]).max((0, 1, 2)).tolist(),
                    "mean_abs_vs_ZOO5_03_21": np.abs(ZA[m03] - ZOO5[m03]).mean((0, 1, 2)).tolist(),
                    "mean_abs_vs_ZOO5_per_hour": {int(h): np.abs(ZA[hte == h] - ZOO5[hte == h]).mean((0, 1, 2)).tolist()
                                                   for h in range(3, 24, 3)}}
    log("zoo a1:", json.dumps(rep["zooa1"]))
    assert max(rep["zooa1"]["check_09_12_15_max_abs_vs_ZOO5"]) < 1e-2, rep["zooa1"]
    dump()

    # ---- (3) U/V distance per test day (T54b)
    dm = A.daily_domain_mean(ctx.G, ctx.t)
    trd = sorted(set(A.day_of(d["ttr"])))
    ted = sorted(set(A.day_of(tte)))
    trX = np.array([dm[x][list(GATE_VARS)] for x in trd])
    teX = np.array([dm[x][list(GATE_VARS)] for x in ted])
    dte = A.mahalanobis(teX, trX)
    rep["gate"] = {"d_test": dte.round(4).tolist(), "days": ted, "max_abs_vs_t54_d_test": float(np.abs(dte.round(3) - d_t54).max()),
                   "n_d_gt_D0": int((dte > D0).sum())}
    log("gate d:", json.dumps({k: v for k, v in rep["gate"].items() if k != "days"}))
    assert len(dte) == len(d_t54) and rep["gate"]["max_abs_vs_t54_d_test"] < 2e-3, rep["gate"]
    del ctx

    # ---- C19
    Cr19 = rollout_coef(coef, W_R19)
    P19 = Rn.assemble_coef([SLOT, ZA, LGBR, AR], Cr19, H0, tte)
    dayi = {x: i for i, x in enumerate(ted)}
    drow = np.array([dayi[x] for x in A.day_of(tte)])
    delta_day = KAPPA * np.maximum(0.0, dte - D0)
    shift = np.zeros((len(tte), 4))
    for b, hh in enumerate(range(0, 24, 3)):
        m = hte == hh
        for v in GATE_VARS:
            w0 = Cr19[b, v, 0] / (1 - alpha[v]) if b == 0 else Cr19[b, v, 0]
            s = np.minimum(delta_day[drow[m]], w0)
            shift[m, v] = s * ((1 - alpha[v]) if b == 0 else 1.0)
    G = (ZA - SLOT)
    for v in GATE_VARS:
        P19[sc, ..., v] += (shift[sc, v][:, None, None] * G[sc, ..., v]).astype(np.float32)
    del G
    assert np.isfinite(P19[sc]).all()
    rep["gate"]["mean_shift_scored"] = shift[sc].mean(0).tolist()
    rep["gate"]["max_shift_scored"] = shift[sc].max(0).tolist()
    np.savez(f"{OUT}/t62_members.npz", SLOT=SLOT[sc], ZOO5=ZOO5[sc], ZOOA1=ZA[sc], LGBR=LGBR[sc], AR=AR[sc],
             H0=np.asarray(H0), tte=tte, coef=coef, d_test=dte)

    f = f"{OUT}/C19.csv"
    write_submission(P19, tte, f)
    c = pd.read_csv(f)
    ck = checks(c)
    r = {"checks": ck, "vs_C18r_rebuilt": diff(c, c18, VARS), "vs_C18r_zip": diff(c, ref, VARS),
         "means": {v: float(c[v].mean()) for v in VARS}, "sha256_csv": sha256(f), "coef": Cr19.tolist()}
    ok = all(v for k, v in ck.items() if k != "n_rows")
    r["sanity_pass"] = ok
    if ok:
        zp = f"{OUT}/C19.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            z.write(f, arcname="C19.csv")
        r["sha256_zip"] = sha256(zp)
        mabs = r["vs_C18r_zip"]
        r["desc"] = DESC + "; mean |C19-C18r| " + ", ".join(f"{v} {mabs[v]['mean_abs']:.4f}" for v in VARS)
        json.dump(r, open(f"{OUT}/C19.json", "w"), indent=1, default=float)
        open(f"{OUT}/C19.txt", "w").write(f"C19: {r['desc']} | csv sha256 {r['sha256_csv']} | zip sha256 "
                                          f"{r['sha256_zip']}\n")
    os.remove(f)
    os.remove(f18)
    rep["C19"] = r
    log("C19 sanity", ck, "mean|d| vs C18r", {v: round(r["vs_C18r_zip"][v]["mean_abs"], 5) for v in VARS},
        "zip", r.get("sha256_zip"))
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    dump()
    log("DONE", rep["minutes"], "min")


if __name__ == "__main__":
    main()
