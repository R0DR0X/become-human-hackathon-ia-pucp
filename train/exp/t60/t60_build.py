"""T60 build (private Kaggle CPU kernel bh-t60-build; odd/tasks/model-iteration.md T60, S32): four quick candidates on top
of C18a from existing members, plus the C18a rebuild checked against C18a.zip.  Never submits (the parent submits).

Pipeline = train/exp/t58/t58_build.py (itself train/exp/t52/t52_build.py): the code cells of
train/submission_notebook.ipynb (TARGET C17b, predict mode) up to the assembly cell -> ENS, ZOO5, LGBR, h00_model, C17;
DA = float32 mean of the 3 saved full-data Da test predictions (kernel output bh-t52-da), as C18a.zip was built.
  C18a   = assemble_coef([0.5 ENS + 0.5 DA, ZOO5, LGBR], C17b coef, H0)            (check vs C18a.zip)
  C18w7  = the same with the U-Net slot 0.3 ENS + 0.7 DA
  C18w10 = the same with the U-Net slot DA
  C18p   = C18a, then the C10 PCA projection (k=75, pca_k75.npz of bh-weights, T12/T15; per variable
           mu + (P - mu) V V^T on the scored rows), then the RH clip (inside bh_repro.apply_pca)
  C18r   = assemble_coef([SLOT, ZOO5, LGBR, AR], C18r coef, H0): the T58 rollout slot at the T58 weights RH/T 0.15,
           U/V 0.10, taken proportionally from the other slots (00 UTC: w (1 - alpha), alpha unchanged); AR =
           t58_lib.ar_member on fold "full" from the notebook 00 UTC model frame; days without a 00 UTC frame -> ZOO5.
C18r runs last inside try/except so the other zips survive a failure of the (never run on the test period) rollout.
Outputs: <out>/<name>.zip (arcname <name>.csv), <name>.json, <name>.txt, t60_build.json.

  python train/exp/t60/t60_build.py --out /kaggle/working/out [--smoke]
"""
import argparse, glob, hashlib, json, os, sys, time, traceback, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T58 = os.path.join(HERE, "..", "t58")
C18A_ZIP_SHA = "7af9ef7824f8b36231b10a9629b7fe808d345699bd2475a4eee81034f28be094"
C18A_CSV_SHA = "d679ae6dc026182e314a43806e5178ef07be654aab1c10951416b9366501d931"
DA_SEEDS = (0, 1, 2)
W_R = {"RH_T": 0.15, "U_V": 0.10}                       # T58 weights (all 12 LOBO blocks agreed)
ASSEMBLY_CELL = 'if TARGET == "C17b":\n    H0 = R.predict_h00('
DESC = {
    "C18r": "C18a + the T54a/T58 linear PC-space rollout from the 00 UTC model frame in its own blend slot, weight "
            "RH/T 0.15, U/V 0.10 taken proportionally from the other slots; T58 LOBO vs C18a analog V1 +0.00115 / "
            "VM +0.00193",
    "C18w7": "C18a with the U-Net slot = 0.3 ens20 + 0.7 mean(3 full-data Da) (C18a: 0.5 / 0.5); rest unchanged",
    "C18w10": "C18a with the U-Net slot = mean(3 full-data Da) only (no ens20); rest unchanged",
    "C18p": "C18a followed by the C10 PCA projection (k=75 per-variable components of all training WRF fields, "
            "pca_k75.npz, T12/T15), then RH clipped to [0, 100]",
}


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
    rep = {"smoke": a.smoke, "w_R": W_R}
    log = lambda *s: print(f"[{(time.time() - t0) / 60:5.1f} min]", *s, flush=True)

    # ---- inputs checked before the long notebook part
    da_files = [one(f"T52Da_full_s{s}_test_scored.npy") for s in DA_SEEDS]
    assert all(da_files), f"missing Da outputs: {da_files}"
    rep["da"] = {}
    for s, f in zip(DA_SEEDS, da_files):
        j = json.load(open(f.replace("_test_scored.npy", ".json")))
        assert j["args"]["split"] == "full" and j["args"]["single_head"] and j["args"]["seed"] == s, j["args"]
        rep["da"][f"s{s}"] = {"file": f, "sha256": sha256(f)}
    ref_zip, ref_csv = one("C18a.zip"), one("C18a.csv")
    if ref_zip:
        assert sha256(ref_zip) == C18A_ZIP_SHA, f"C18a.zip sha256 mismatch: {ref_zip}"
    else:
        assert ref_csv and sha256(ref_csv) == C18A_CSV_SHA, f"C18a reference missing or wrong: {ref_csv}"
    rep["c18a_reference"] = ref_zip or ref_csv

    nb = os.path.join("/kaggle/working/bh", "train", "submission_notebook.ipynb")
    ns = run_notebook_until_assembly(nb)
    Rn, ENS, ZOO5, LGBR, C17 = ns["R"], ns["ENS"], ns["ZOO5"], ns["LGBR"], ns["C17"]
    sys.path[:0] = [T58, os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t29"),
                    os.path.join(HERE, "..", "t25")]
    from common import write_submission, hours, find, VARS
    import pandas as pd
    d = ns["d"]
    tte = d["tte"]
    sc = hours(tte) % 3 == 0
    log("notebook part done")

    # ---- DA and the slots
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
    P = {}
    P["C18a"] = Rn.assemble_coef([(0.5 * ENS + 0.5 * DA).astype(np.float32), ZOO5, LGBR], coef, H0, tte)
    P["C18w7"] = Rn.assemble_coef([(0.3 * ENS + 0.7 * DA).astype(np.float32), ZOO5, LGBR], coef, H0, tte)
    P["C18w10"] = Rn.assemble_coef([DA.astype(np.float32), ZOO5, LGBR], coef, H0, tte)
    # PCA k=75 (C10 basis, saved in bh-weights and sha256-checked by the notebook's predict cell)
    MODELS, manifest = ns["MODELS"], ns["manifest"]
    pf = os.path.join(MODELS, manifest["pca"]["file"])
    assert Rn.sha256(pf) == manifest["files"][manifest["pca"]["file"]], pf
    mu, V = Rn.load_pca(pf)
    assert V.shape[2] == 75 == manifest["pca"]["k"], (V.shape, manifest["pca"])
    rep["pca"] = {"file": pf, "sha256": Rn.sha256(pf), "k": int(V.shape[2]), "manifest": manifest["pca"]}
    Pp = np.full_like(P["C18a"], np.nan)
    Pp[sc] = Rn.apply_pca(P["C18a"][sc], tte[sc], mu, V)
    P["C18p"] = Pp
    del Pp, mu, V
    for k, x in P.items():
        assert np.isfinite(x[sc]).all(), k
    log("C18a, C18w7, C18w10, C18p assembled")

    sample = pd.read_csv(find("sample_submission.csv"))
    if ref_zip:
        with zipfile.ZipFile(ref_zip) as z:
            assert z.namelist() == ["C18a.csv"], z.namelist()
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

    fa = f"{OUT}/C18a_rebuilt{sfx}.csv"
    write_submission(P["C18a"], tte, fa)
    ca = pd.read_csv(fa)
    rep["checks_C18a_rebuilt"] = checks(ca)
    rep["C18a_rebuilt_vs_C18a_zip"] = diff(ca, ref, VARS)
    rep["C18a_rebuilt_csv_sha256"] = sha256(fa)
    rep["C18a_rebuilt_equals_zip_csv"] = rep["C18a_rebuilt_csv_sha256"] == C18A_CSV_SHA
    log("C18a rebuilt vs C18a.zip:", json.dumps(rep["C18a_rebuilt_vs_C18a_zip"]), "csv identical:",
        rep["C18a_rebuilt_equals_zip_csv"])
    if not a.smoke:
        assert max(x["max_abs"] for x in rep["C18a_rebuilt_vs_C18a_zip"].values()) < 0.05, rep["C18a_rebuilt_vs_C18a_zip"]
    rep["means"] = {"C18a_zip": {v: float(ref[v].mean()) for v in VARS},
                    "C18a_rebuilt": {v: float(ca[v].mean()) for v in VARS}}
    rep["cands"] = {}

    def emit(name, arr, extra=None):
        f = f"{OUT}/{name}{sfx}.csv"
        write_submission(arr, tte, f)
        c = pd.read_csv(f)
        ck = checks(c)
        r = {"checks": ck, "vs_C18a_rebuilt": diff(c, ca, VARS), "vs_C18a_zip": diff(c, ref, VARS),
             "means": {v: float(c[v].mean()) for v in VARS}, "sha256_csv": sha256(f)}
        if extra:
            r.update(extra)
        ok = all(v for k, v in ck.items() if k != "n_rows")
        r["sanity_pass"] = ok
        if ok and not a.smoke:
            zp = f"{OUT}/{name}.zip"
            with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
                z.write(f, arcname=f"{name}.csv")
            r["sha256_zip"] = sha256(zp)
            mabs = r["vs_C18a_rebuilt"]
            r["desc"] = DESC[name] + "; mean |" + name + "-C18a| " + ", ".join(
                f"{v} {mabs[v]['mean_abs']:.4f}" for v in VARS)
            json.dump(r, open(f"{OUT}/{name}.json", "w"), indent=1, default=float)
            open(f"{OUT}/{name}.txt", "w").write(f"{name}: {r['desc']} | csv sha256 {r['sha256_csv']} | zip sha256 "
                                                 f"{r['sha256_zip']}\n")
        os.remove(f)
        rep["cands"][name] = r
        log(name, "sanity", ck, "mean|d| vs C18a", {v: round(r["vs_C18a_rebuilt"][v]["mean_abs"], 5) for v in VARS},
            "zip", r.get("sha256_zip"))
        json.dump(rep, open(f"{OUT}/t60_build{sfx}.json", "w"), indent=1, default=float)

    for name in ("C18w7", "C18w10", "C18p"):
        emit(name, P[name])
        del P[name]

    # ---- C18r (rollout on the test period), last
    try:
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
        info["scored_rows_filled_with_zoo5"] = nfill
        info["seconds"] = round(time.time() - ta, 1)
        info["test_means_scored"] = dict(zip(VARS, Par.mean((0, 1, 2)).round(4).tolist()))
        info["mean_abs_R_vs_C18a_scored"] = dict(zip(VARS, np.abs(Par - P["C18a"][sc]).mean((0, 1, 2)).round(4).tolist()))
        info.pop("inner_days", None)
        rep["R"] = info
        log("R test:", json.dumps(info, default=float))
        del ctx, Xg
        Cr = np.zeros((8, 4, 5))
        for g, vs in T.GROUPS.items():
            for v in vs:
                Cr[:, v, :3] = (1 - W_R[g]) * coef[:, v, :3]
                Cr[1:, v, 3] = W_R[g]
                Cr[0, v, 3] = W_R[g] * (1 - alpha[v])
                Cr[:, v, 4] = coef[:, v, 3]
        assert np.allclose(Cr[1:, :, :4].sum(2), 1) and np.allclose(Cr[0].sum(1), 1)
        SLOT = (0.5 * ENS + 0.5 * DA).astype(np.float32)
        P18r = Rn.assemble_coef([SLOT, ZOO5, LGBR, AR], Cr, H0, tte)
        assert np.isfinite(P18r[sc]).all()
        emit("C18r", P18r, {"coef": Cr.tolist(), "w": W_R})
    except Exception as e:
        rep["C18r_error"] = traceback.format_exc()
        log("C18r FAILED", repr(e))
        traceback.print_exc()
    os.remove(fa)
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    json.dump(rep, open(f"{OUT}/t60_build{sfx}.json", "w"), indent=1, default=float)
    log("DONE", rep["minutes"], "min")


if __name__ == "__main__":
    main()
