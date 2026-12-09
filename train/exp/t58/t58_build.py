"""T58 build (private Kaggle CPU kernel bh-t58-build): C18a rebuilt with the T52 pipeline and checked against C18a.zip,
the T54 (a) rollout member R on the test period, and C18r = C18a + the R slot at the weights chosen on all 12 blocks
by bh-t58-val (PREREG.md).  Runs only if bh-t58-val passed the L94 rule.  Never submits.

Pipeline (train/exp/t52/t52_build.py): the code cells of train/submission_notebook.ipynb (TARGET C17b, predict mode)
up to the assembly cell -> ENS, ZOO5, LGBR, h00_model, C17; then with the notebook's R.assemble_coef:
  C18a = assemble_coef([SLOT, ZOO5, LGBR],     C17 coef,  H0, tte),  SLOT = 0.5 ENS + 0.5 DA (bh-t52-da, 3 seeds)
  C18r = assemble_coef([SLOT, ZOO5, LGBR, AR], C18r coef, H0, tte)
C18r coef: per variable v in group g, the C17b coefficients of [SLOT, ZOO5, LGBR] times (1 - w_g), the R slot w_g
(w_g * (1 - alpha_v) at 00 UTC), the 00 UTC alpha unchanged (t58_lib.weights / coef, the validation layout).
AR: t58_lib.ar_member on fold "full" (basis and AR on all training days, lambda from the last 14 training days,
initial state = the projected notebook h00_model at each test 00 UTC frame); test days without a 00 UTC frame take
ZOO5; RH clipped.

  python train/exp/t58/t58_build.py --out /kaggle/working/out [--smoke]
--smoke: BH_SMOKE=1 notebook path (1 U-Net member), no C18a match assert, weights 0.15 / 0.15 if bh-t58-val did not
pass, outputs named *_smoke and no zip.
"""
import argparse, glob, hashlib, json, os, sys, time, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
C18A_ZIP_SHA = "7af9ef7824f8b36231b10a9629b7fe808d345699bd2475a4eee81034f28be094"
C18A_CSV_SHA = "d679ae6dc026182e314a43806e5178ef07be654aab1c10951416b9366501d931"
DA_SEEDS = (0, 1, 2)
ASSEMBLY_CELL = 'if TARGET == "C17b":\n    H0 = R.predict_h00('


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    OUT = os.path.abspath(a.out)
    os.makedirs(OUT, exist_ok=True)
    os.environ.update(BH_MODE="predict", BH_TARGET="C17b", BH_SMOKE="1" if a.smoke else "0")
    os.environ.setdefault("BH_OUT", "/kaggle/working/nbout")
    sfx = "_smoke" if a.smoke else ""
    rep = {"smoke": a.smoke}

    # ---- inputs checked before the long notebook part
    vj = one("t58_val.json")
    val = json.load(open(vj)) if vj else None
    passed = bool(val and val.get("verdict") == "pass" and not val.get("smoke_groups"))
    if passed:
        w = {g: float(x) for g, x in val["lobo"]["w_all_12_blocks"].items()}
    else:
        assert a.smoke, f"bh-t58-val did not pass (or is missing): {vj} {val and val.get('verdict')}"
        w = {"RH_T": 0.15, "U_V": 0.15}
    rep["val_json"], rep["val_verdict"], rep["w"] = vj, val and val.get("verdict"), w
    if val:
        rep["val_lobo"] = {f: {k: val["lobo"]["report"][f][k] for k in ("gain", "p5", "block_gains")}
                           for f in ("V1", "VM")}
    da_files = [one(f"T52Da_full_s{s}_test_scored.npy") for s in DA_SEEDS]
    assert all(da_files), f"missing Da outputs: {da_files}"
    rep["da"] = {}
    for s, f in zip(DA_SEEDS, da_files):
        j = json.load(open(f.replace("_test_scored.npy", ".json")))
        assert j["args"]["split"] == "full" and j["args"]["single_head"] and j["args"]["seed"] == s, j["args"]
        rep["da"][f"s{s}"] = {"file": f, "sha256": sha256(f)}
    ref_zip, ref_csv = one("C18a.zip"), one("C18a.csv")     # kernel output of bh-t52-build (zip, or extracted)
    if ref_zip:
        assert sha256(ref_zip) == C18A_ZIP_SHA, f"C18a.zip sha256 mismatch: {ref_zip}"
    else:
        assert ref_csv and sha256(ref_csv) == C18A_CSV_SHA, f"C18a reference missing or wrong: {ref_csv}"
    rep["c18a_reference"] = ref_zip or ref_csv

    nb = os.path.join("/kaggle/working/bh", "train", "submission_notebook.ipynb")
    ns = run_notebook_until_assembly(nb)
    Rn, ENS, ZOO5, LGBR, C17 = ns["R"], ns["ENS"], ns["ZOO5"], ns["LGBR"], ns["C17"]
    sys.path[:0] = [HERE, os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t29"),
                    os.path.join(HERE, "..", "t25")]
    from common import write_submission, hours, find, VARS
    import pandas as pd
    import t58_lib as T
    import t54_lib as A
    import zoo
    import h00 as H
    d = ns["d"]
    tte = d["tte"]
    sc = hours(tte) % 3 == 0

    # ---- C18a exactly as bh-t52-build
    seeds = [np.load(f).astype(np.float32) for f in da_files]
    for x in seeds:
        assert x.shape == (int(sc.sum()), 70, 35, 4) and np.isfinite(x).all(), x.shape
    Dm = np.mean(seeds, axis=0)
    del seeds
    DA = np.full_like(ENS, np.nan)
    DA[sc] = Dm
    SLOT = (0.5 * ENS + 0.5 * DA).astype(np.float32)
    H0 = Rn.predict_h00(ns["h00_model"], d)
    coef = np.asarray(C17["coef"], np.float64)
    assert coef.shape == (8, 4, 4)
    alpha = coef[0, :, 3]
    assert np.allclose(coef[1:, :, :3], T.W17[None]) and np.allclose(coef[0, :, :3], T.W17 * (1 - alpha)[:, None])
    rep["alpha_C17"] = alpha.tolist()
    P18a = Rn.assemble_coef([SLOT, ZOO5, LGBR], coef, H0, tte)

    # ---- R on the test period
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
    info["scored_rows_filled_with_zoo5"] = nfill
    info["seconds"] = round(time.time() - ta, 1)
    info["test_means_scored"] = dict(zip(VARS, Par.mean((0, 1, 2)).round(4).tolist()))
    info["mean_abs_R_vs_C18a_scored"] = dict(zip(VARS, np.abs(Par - P18a[sc]).mean((0, 1, 2)).round(4).tolist()))
    rep["R"] = {k: v for k, v in info.items()}
    print("R test:", json.dumps({k: v for k, v in info.items() if k != "inner_days"}, default=float), flush=True)
    del ctx

    # ---- C18r coefficients: [SLOT, ZOO5, LGBR, AR, h00]
    Cr = np.zeros((8, 4, 5))
    for g, vs in T.GROUPS.items():
        for v in vs:
            Cr[:, v, :3] = (1 - w[g]) * coef[:, v, :3]
            Cr[1:, v, 3] = w[g]
            Cr[0, v, 3] = w[g] * (1 - alpha[v])
            Cr[:, v, 4] = coef[:, v, 3]
    assert np.allclose(Cr[1:, :, :4].sum(2), 1) and np.allclose(Cr[0].sum(1), 1)
    assert np.allclose(Cr, T.coef(T.weights(w)[:, [0, 2, 3, 4]] + np.c_[T.weights(w)[:, 1], np.zeros((4, 3))], alpha))
    P18r = Rn.assemble_coef([SLOT, ZOO5, LGBR, AR], Cr, H0, tte)
    rep["coef_C18r"] = Cr.tolist()
    for P in (P18a, P18r):
        assert np.isfinite(P[sc]).all()
    rep["array_mean_abs_C18r_minus_C18a_scored"] = dict(zip(VARS, np.abs(P18r[sc] - P18a[sc]).mean((0, 1, 2)).round(5).tolist()))

    f18a, f18r = f"{OUT}/C18a_rebuilt{sfx}.csv", f"{OUT}/C18r{sfx}.csv"
    write_submission(P18a, tte, f18a)
    write_submission(P18r, tte, f18r)
    sample = pd.read_csv(find("sample_submission.csv"))
    ca, cr = pd.read_csv(f18a), pd.read_csv(f18r)
    if ref_zip:
        with zipfile.ZipFile(ref_zip) as z:
            nm = z.namelist()
            assert nm == ["C18a.csv"], nm
            with z.open("C18a.csv") as fh:
                ref = pd.read_csv(fh)
    else:
        ref = pd.read_csv(ref_csv)

    def checks(c):
        num = c[VARS].to_numpy()
        return {"columns": list(c.columns) == list(sample.columns), "rows": len(c) == len(sample),
                "ids": bool(len(c) == len(sample) and (c["id"].values == sample["id"].values).all()),
                "finite": bool(np.isfinite(num).all()), "no_nan": not c.isna().any().any(),
                "RH_in_0_100": bool(c["RH"].between(0, 100).all()), "n_rows": int(len(c))}

    rep["checks_C18r"] = checks(cr)
    rep["checks_C18a_rebuilt"] = checks(ca)
    rep["C18a_rebuilt_vs_C18a_zip"] = diff(ca, ref, VARS)
    rep["C18a_rebuilt_csv_sha256"] = sha256(f18a)
    rep["C18a_rebuilt_equals_zip_csv"] = rep["C18a_rebuilt_csv_sha256"] == C18A_CSV_SHA
    rep["C18r_vs_C18a_rebuilt"] = diff(cr, ca, VARS)
    rep["C18r_vs_C18a_zip"] = diff(cr, ref, VARS)
    rep["means"] = {n: {v: float(c[v].mean()) for v in VARS} for n, c in (("C18a_zip", ref), ("C18a_rebuilt", ca),
                                                                           ("C18r", cr))}
    rep["sha256_csv_C18r"] = sha256(f18r)
    print("C18a rebuilt vs C18a.zip:", json.dumps(rep["C18a_rebuilt_vs_C18a_zip"]), "csv identical:",
          rep["C18a_rebuilt_equals_zip_csv"], flush=True)
    print("C18r vs C18a rebuilt:", json.dumps(rep["C18r_vs_C18a_rebuilt"]), flush=True)
    print("C18r checks:", rep["checks_C18r"], flush=True)
    assert all(v for k, v in rep["checks_C18r"].items() if k != "n_rows"), rep["checks_C18r"]
    if not a.smoke:
        assert max(x["max_abs"] for x in rep["C18a_rebuilt_vs_C18a_zip"].values()) < 0.05, rep["C18a_rebuilt_vs_C18a_zip"]
        zp = f"{OUT}/C18r.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            z.write(f18r, arcname="C18r.csv")
        rep["sha256_zip"] = sha256(zp)
        lv = rep["val_lobo"]
        mabs = rep["C18r_vs_C18a_rebuilt"]
        desc = (f"C18a + the T54a linear PC-space rollout from the 00 UTC frame as its own blend slot, weight "
                f"RH/T {w['RH_T']:.2f}, U/V {w['U_V']:.2f} taken proportionally from the other slots (T58, LOBO over "
                f"V1+VM blocks); validation vs the C18a analog V1 {lv['V1']['gain']:+.5f} (p05 {lv['V1']['p5']:+.5f}) "
                f"/ VM {lv['VM']['gain']:+.5f}; mean |C18r-C18a| "
                + ", ".join(f"{v} {mabs[v]['mean_abs']:.4f}" for v in VARS))
        rep["desc"] = desc
        json.dump({"desc": desc, "sha256_zip": rep["sha256_zip"], "sha256_csv": rep["sha256_csv_C18r"], "w": w,
                   "coef": rep["coef_C18r"], "mean_abs_vs_C18a_rebuilt": mabs, "checks": rep["checks_C18r"],
                   "val_lobo": lv}, open(f"{OUT}/C18r.json", "w"), indent=1)
        open(f"{OUT}/C18r.txt", "w").write(f"C18r: {desc} | csv sha256 {rep['sha256_csv_C18r']} | zip sha256 "
                                           f"{rep['sha256_zip']}\n")
    os.remove(f18a)
    os.remove(f18r)
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    json.dump(rep, open(f"{OUT}/t58_build{sfx}.json", "w"), indent=1, default=float)
    print("DONE", rep["minutes"], "min", flush=True)


if __name__ == "__main__":
    main()
