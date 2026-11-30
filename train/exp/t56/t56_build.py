"""T56 build (private Kaggle CPU kernel bh-t56-build): C17b and C18a rebuilt with the T52 pipeline, and
C18c = C18a with 10 Da seeds in the half U-Net slot.  Never submits.  Logic copied from train/exp/t52/t52_build.py.

Pipeline: the code cells of train/submission_notebook.ipynb (TARGET C17b, predict mode) run in one namespace up to,
not including, the assembly cell, leaving ENS, ZOO5, LGBR, h00_model and the C17b recipe C17.  Then with R.assemble_coef
and the stored C17b coefficients:
  C17b = assemble_coef([ENS, ZOO5, LGBR])                         check vs C17b.csv (bh-t52-c17bref)
  C18a = assemble_coef([0.5 ENS + 0.5 DA3, ZOO5, LGBR])           check vs C18a.csv (kernel output bh-t52-build)
  C18c = assemble_coef([0.5 ENS + 0.5 DA10, ZOO5, LGBR])
DA3  = float32 mean of T52Da_full_s{0,1,2}_test_scored.npy (bh-t52-da; dualnet.py --single-head --split full).
DA10 (--variant da10, T56 PRIMARY A) = float32 mean of those 3 and T56Da_full_s{3..9}_test_scored.npy (bh-t56-full;
     dualnet56.py --single-head --split full --ema-extra 0.998,0.9995, Da readout = EMA 0.999).
DA10 (--variant s10, PRIMARY B) = float32 mean of T56Da_full_s{0..9}_snap_test_scored.npy (needs full seeds 0-9).
Checks in <out>/t56_build.json: C17b / C18a rebuilt vs their reference CSVs (max / mean |diff|, sha256), C18c finite,
RH in [0, 100], columns / ids / rows equal sample_submission.csv, |C18c - C18a| per variable.
Output: <out>/C18c.zip (arcname C18c.csv), C18c.txt, C18c.json.
  python train/exp/t56/t56_build.py --out /kaggle/working/out [--variant da10|s10] [--smoke]
--smoke: BH_SMOKE=1 notebook path (1 U-Net member); without bh-t56-full DA10 := DA3 (code path only, C18c == C18a).
"""
import argparse, glob, hashlib, json, os, sys, time, zipfile
import numpy as np

C17B_ZIP_SHA = "aa105b3959b8ef4fcfa2d74f8fa741bbf23c8aad093248a8547624c2dac5dc20"
C17B_CSV_SHA = "d88716f0f752d3be7f8c6e6045c278186887175c7701c102903b33fe9e2061e5"
C18A_ZIP_SHA = "7af9ef7824f8b36231b10a9629b7fe808d345699bd2475a4eee81034f28be094"
C18A_CSV_SHA = "d679ae6dc026182e314a43806e5178ef07be654aab1c10951416b9366501d931"
ASSEMBLY_CELL = 'if TARGET == "C17b":\n    H0 = R.predict_h00('
# validation (T56 eval, bh-t56) filled in from train/exp/t56/out/bh-t56/out/t56_eval.json before the build is pushed
VALID = {"da10": "T56 10-seed Da analog vs the C18a analog: see train/exp/t56/README.md",
         "s10": "T56 10-seed snapshot analog vs the C18a analog: see train/exp/t56/README.md"}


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


def ref_csv(csv_name, zip_name, csv_sha, zip_sha):
    c, z = one(csv_name), one(zip_name)
    if c:
        assert sha256(c) == csv_sha, f"{csv_name} sha256 mismatch"
        return c
    assert z and sha256(z) == zip_sha, f"{zip_name} missing or wrong: {z}"
    return z


def load_runs(files, checks):
    rep = {}
    for f, (kind, seed) in zip(files, checks):
        j = json.load(open(f.replace("_snap_test_scored.npy", ".json").replace("_test_scored.npy", ".json")))
        assert j["args"]["split"] == "full" and j["args"]["single_head"] and j["args"]["seed"] == seed, j["args"]
        assert j["model"] == "T47 dualnet --single-head" and j["at00"] == "model", j
        assert j["args"]["epochs"] == 40 and j["args"]["width"] == 64 and j["args"]["max_train"] == 0, j["args"]
        if kind != "t52":
            assert j["args"]["ema_extra"] == "0.998,0.9995" and j["args"]["ema"] == 0.999, j["args"]
        rep[os.path.basename(f)] = {"sha256": sha256(f), "kind": kind, "seed": seed, "minutes": j["minutes"],
                                    "final_loss": j["hist"][-1]["loss"], "loss_rows": j["loss_rows"]}
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="da10", choices=["da10", "s10"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    OUT = os.path.abspath(a.out)
    os.makedirs(OUT, exist_ok=True)
    os.environ.update(BH_MODE="predict", BH_TARGET="C17b", BH_SMOKE="1" if a.smoke else "0")
    os.environ.setdefault("BH_OUT", "/kaggle/working/nbout")
    sfx = "_smoke" if a.smoke else ""
    rep = {"smoke": a.smoke, "variant": a.variant}

    da3 = [one(f"T52Da_full_s{s}_test_scored.npy") for s in (0, 1, 2)]
    assert all(da3), da3
    rep["da3"] = load_runs(da3, [("t52", s) for s in (0, 1, 2)])
    if a.variant == "da10":
        new = [one(f"T56Da_full_s{s}_test_scored.npy") for s in range(3, 10)]
        files10, checks10 = da3 + new, [("t52", s) for s in (0, 1, 2)] + [("t56", s) for s in range(3, 10)]
    else:
        new = [one(f"T56Da_full_s{s}_snap_test_scored.npy") for s in range(10)]
        files10, checks10 = new, [("t56 snap", s) for s in range(10)]
    if not all(new):
        assert a.smoke, f"missing T56 full outputs: {new}"
        files10 = None
        rep["da10"] = "smoke: DA10 := DA3"
    else:
        rep["da10"] = load_runs(files10, checks10)
    REF17 = ref_csv("C17b.csv", "C17b.zip", C17B_CSV_SHA, C17B_ZIP_SHA)
    REF18 = ref_csv("C18a.csv", "C18a.zip", C18A_CSV_SHA, C18A_ZIP_SHA)
    rep["references"] = {"C17b": REF17, "C18a": REF18}

    nb = os.path.join("/kaggle/working/bh", "train", "submission_notebook.ipynb")
    ns = run_notebook_until_assembly(nb)
    R, d, ENS, ZOO5, LGBR, C17 = ns["R"], ns["d"], ns["ENS"], ns["ZOO5"], ns["LGBR"], ns["C17"]
    from common import write_submission, hours, find, VARS
    import pandas as pd
    tte = d["tte"]
    sc = hours(tte) % 3 == 0

    def seed_mean(files):
        xs = [np.load(f).astype(np.float32) for f in files]
        for x in xs:
            assert x.shape == (int(sc.sum()), 70, 35, 4) and np.isfinite(x).all(), x.shape
        return np.mean(xs, axis=0), xs

    D3, xs3 = seed_mean(da3)
    if files10:
        D10, xs10 = seed_mean(files10)
        rep["da10_diag"] = {
            "mean_abs_seed_vs_seedmean": dict(zip(VARS, np.mean([np.abs(x - D10).mean((0, 1, 2)) for x in xs10], 0).round(4).tolist())),
            "mean_abs_da10_vs_da3": dict(zip(VARS, np.abs(D10 - D3).mean((0, 1, 2)).round(4).tolist())),
            "mean_abs_da10_vs_ens20": dict(zip(VARS, np.abs(D10 - ENS[sc]).mean((0, 1, 2)).round(4).tolist())),
            "seed_means_scored": {f"{k}": dict(zip(VARS, x.mean((0, 1, 2)).round(4).tolist())) for k, x in enumerate(xs10)}}
        del xs10
    else:
        D10 = D3.copy()
    del xs3

    def slot(Dm):
        DA = np.full_like(ENS, np.nan)
        DA[sc] = Dm
        return (0.5 * ENS + 0.5 * DA).astype(np.float32)

    H0 = R.predict_h00(ns["h00_model"], d)
    coef = C17["coef"]
    P17 = R.assemble_coef([ENS, ZOO5, LGBR], coef, H0, tte)
    P18a = R.assemble_coef([slot(D3), ZOO5, LGBR], coef, H0, tte)
    P18c = R.assemble_coef([slot(D10), ZOO5, LGBR], coef, H0, tte)
    rep["coef"] = coef
    for P in (P17, P18a, P18c):
        assert np.isfinite(P[sc]).all()

    f17, f18a, f18c = (f"{OUT}/{n}{sfx}.csv" for n in ("C17b_rebuilt", "C18a_rebuilt", "C18c"))
    write_submission(P17, tte, f17)
    write_submission(P18a, tte, f18a)
    write_submission(P18c, tte, f18c)
    sample = pd.read_csv(find("sample_submission.csv"))
    c17, c18a, c18c = pd.read_csv(f17), pd.read_csv(f18a), pd.read_csv(f18c)
    r17, r18 = pd.read_csv(REF17), pd.read_csv(REF18)

    def checks(c):
        num = c[VARS].to_numpy()
        return {"columns": list(c.columns) == list(sample.columns), "rows": len(c) == len(sample),
                "ids": bool(len(c) == len(sample) and (c["id"].values == sample["id"].values).all()),
                "finite": bool(np.isfinite(num).all()), "no_nan": not c.isna().any().any(),
                "RH_in_0_100": bool(c["RH"].between(0, 100).all()), "n_rows": int(len(c))}

    rep["checks_C18c"] = checks(c18c)
    rep["checks_C18a_rebuilt"] = checks(c18a)
    rep["C17b_rebuilt_vs_C17b_csv"] = diff(c17, r17, VARS)
    rep["C18a_rebuilt_vs_C18a_csv"] = diff(c18a, r18, VARS)
    rep["C18c_vs_C18a_rebuilt"] = diff(c18c, c18a, VARS)
    rep["C18c_vs_C18a_csv"] = diff(c18c, r18, VARS)
    rep["C18c_vs_C17b_csv"] = diff(c18c, r17, VARS)
    rep["means"] = {n: {v: float(c[v].mean()) for v in VARS}
                    for n, c in (("C17b_csv", r17), ("C18a_csv", r18), ("C18a_rebuilt", c18a), ("C18c", c18c))}
    rep["sha256_csv"] = {"C17b_rebuilt": sha256(f17), "C18a_rebuilt": sha256(f18a), "C18c": sha256(f18c)}
    rep["C18a_rebuilt_csv_identical"] = rep["sha256_csv"]["C18a_rebuilt"] == C18A_CSV_SHA
    for k in ("C17b_rebuilt_vs_C17b_csv", "C18a_rebuilt_vs_C18a_csv", "C18c_vs_C18a_rebuilt"):
        print(k, json.dumps(rep[k]), flush=True)
    print("C18a rebuilt csv identical to C18a.csv:", rep["C18a_rebuilt_csv_identical"], flush=True)
    print("C18c checks:", rep["checks_C18c"], flush=True)
    assert all(v for k, v in rep["checks_C18c"].items() if k != "n_rows"), rep["checks_C18c"]
    if not a.smoke:
        assert max(x["max_abs"] for x in rep["C17b_rebuilt_vs_C17b_csv"].values()) < 0.05, rep["C17b_rebuilt_vs_C17b_csv"]
        assert max(x["max_abs"] for x in rep["C18a_rebuilt_vs_C18a_csv"].values()) < 0.05, rep["C18a_rebuilt_vs_C18a_csv"]
        zp = f"{OUT}/C18c.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            z.write(f18c, arcname="C18c.csv")
        rep["sha256_zip"] = sha256(zp)
        mabs = rep["C18c_vs_C18a_rebuilt"]
        members = ("T52Da_full_s0-2 (dualnet.py) + T56Da_full_s3-9 (dualnet56.py, EMA 0.999 readout)"
                   if a.variant == "da10" else "T56Da_full_s0-9 snapshot readouts (mean of EMA 0.999/0.998/0.9995)")
        desc = (f"C18a with 10 Da seeds: C17b with its U-Net slot = 0.5 ens20 + 0.5 mean of 10 full-data Da "
                f"(--single-head; {members}); zoo5, LGBr, per-variable weights and the 00 UTC model unchanged; "
                f"{VALID[a.variant]}; mean |C18c-C18a| " + ", ".join(f"{v} {mabs[v]['mean_abs']:.4f}" for v in VARS))
        rep["desc"] = desc
        json.dump({"desc": desc, "sha256_zip": rep["sha256_zip"], "sha256_csv": rep["sha256_csv"]["C18c"],
                   "variant": a.variant, "slot": f"0.5 ens20 + 0.5 mean({members})", "coef": coef,
                   "da10": rep["da10"], "mean_abs_vs_C18a_rebuilt": mabs, "checks": rep["checks_C18c"]},
                  open(f"{OUT}/C18c.json", "w"), indent=1)
        open(f"{OUT}/C18c.txt", "w").write(f"C18c: {desc} | csv sha256 {rep['sha256_csv']['C18c']} | "
                                           f"zip sha256 {rep['sha256_zip']}\n")
    for f in (f17, f18a, f18c):
        os.remove(f)
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    json.dump(rep, open(f"{OUT}/t56_build{sfx}.json", "w"), indent=1, default=float)
    print("DONE", rep["minutes"], "min", flush=True)


if __name__ == "__main__":
    main()
