"""T57 build (private Kaggle CPU kernel bh-t57-build): C17b and C18a rebuilt with the T52 pipeline, and C18b = C18a with
the U and V channels of its U-Net slot taken from 0.5 ens20 + 0.5 mean(Db seeds) instead of 0.5 ens20 + 0.5 mean(Da
seeds); RH and T keep Da; zoo5, LGBr, the per-variable weights, the 00 UTC model and its alphas unchanged.  Never submits.

Reuses train/exp/t52/t52_build.py (imported, not edited): the notebook code cells of train/submission_notebook.ipynb
(TARGET C17b, predict mode) run up to the assembly cell, then R.assemble_coef with the stored C17b coefficients:
  C17b = assemble_coef([ENS,    ZOO5, LGBR], ...)
  C18a = assemble_coef([SLOT_a, ZOO5, LGBR], ...)   SLOT_a = 0.5 ENS + 0.5 DA                 (T52)
  C18b = assemble_coef([SLOT_b, ZOO5, LGBR], ...)   SLOT_b = SLOT_a with U, V := 0.5 ENS + 0.5 DB
DA = float32 mean of T52Da_full_s{0,1,2}_test_scored.npy (kernel output bh-t52-da, dualnet.py --single-head --split full)
DB = float32 mean of T57Db_full_s{0,1,2}_test_scored.npy (kernel output bh-t57-dbfull, dualnet.py --keep-hours 0,1
     --split full), both on the scored test hours.
Checks (t57_build.json): C17b rebuilt vs C17b.csv (dataset bh-t52-c17bref); C18a rebuilt vs T52's C18a.zip (kernel
output bh-t52-build, zip sha256 7af9ef78...); C18b RH and T byte-equal to the rebuilt C18a; format checks of C18b.
Output: <out>/C18b.zip (arcname C18b.csv), C18b.txt, C18b.json.
  python train/exp/t57/t57_build.py --out /kaggle/working/out
"""
import argparse, json, os, sys, time, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "t52"))
import numpy as np
from t52_build import C17B_CSV_SHA, C17B_ZIP_SHA, diff, one, run_notebook_until_assembly, sha256

C18A_ZIP_SHA = "7af9ef7824f8b36231b10a9629b7fe808d345699bd2475a4eee81034f28be094"
C18A_CSV_SHA = "d679ae6dc026182e314a43806e5178ef07be654aab1c10951416b9366501d931"
SEEDS = (0, 1, 2)
# offline check (bh-t57-db, t57_eval.json): the C18b analog vs the C18a analog
VAL = "C18b analog vs C18a analog {VAL_GAINS}"


def load_seeds(prefix, model, rep, key):
    files = [one(f"{prefix}{s}_test_scored.npy") for s in SEEDS]
    assert all(files), f"missing {prefix}*: {files}"
    rep[key] = {}
    for s, f in zip(SEEDS, files):
        j = json.load(open(f.replace("_test_scored.npy", ".json")))
        assert j["args"]["split"] == "full" and j["args"]["seed"] == s and j["model"] == model and j["at00"] == "model", j
        rep[key][f"s{s}"] = {"file": f, "sha256": sha256(f), "loss_rows": j["loss_rows"], "minutes": j["minutes"],
                             "final_loss": j["hist"][-1]["loss"], "params": j["params"]}
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    OUT = os.path.abspath(a.out)
    os.makedirs(OUT, exist_ok=True)
    os.environ.update(BH_MODE="predict", BH_TARGET="C17b", BH_SMOKE="0")
    os.environ.setdefault("BH_OUT", "/kaggle/working/nbout")
    rep = {}
    da_files = load_seeds("T52Da_full_s", "T47 dualnet --single-head", rep, "da")
    db_files = load_seeds("T57Db_full_s", "T47 dualnet --keep-hours 0,1", rep, "db")
    ref17 = one("C17b.csv") or one("C17b.zip")
    assert ref17 and sha256(ref17) in (C17B_CSV_SHA, C17B_ZIP_SHA), ref17
    ref18 = one("C18a.zip")
    assert ref18 and sha256(ref18) == C18A_ZIP_SHA, ref18
    rep["references"] = {"C17b": ref17, "C18a": ref18}

    ns = run_notebook_until_assembly(os.path.join("/kaggle/working/bh", "train", "submission_notebook.ipynb"))
    R, d, ENS, ZOO5, LGBR, C17 = ns["R"], ns["d"], ns["ENS"], ns["ZOO5"], ns["LGBR"], ns["C17"]
    from common import write_submission, hours, find, VARS
    import pandas as pd
    tte = d["tte"]
    sc = hours(tte) % 3 == 0

    def seed_mean(files, tag):
        xs = [np.load(f).astype(np.float32) for f in files]
        for x in xs:
            assert x.shape == (int(sc.sum()), 70, 35, 4) and np.isfinite(x).all(), x.shape
        m = np.mean(xs, axis=0)
        rep[f"{tag}_diag"] = {
            "mean_abs_seed_vs_seedmean": dict(zip(VARS, np.mean([np.abs(x - m).mean((0, 1, 2)) for x in xs], 0).round(4).tolist())),
            "mean_abs_vs_ens20": dict(zip(VARS, np.abs(m - ENS[sc]).mean((0, 1, 2)).round(4).tolist())),
            "means_scored": dict(zip(VARS, m.mean((0, 1, 2)).round(4).tolist()))}
        full = np.full_like(ENS, np.nan)
        full[sc] = m
        return full

    DA, DB = seed_mean(da_files, "da"), seed_mean(db_files, "db")
    rep["mean_abs_db_vs_da_scored"] = dict(zip(VARS, np.abs(DB[sc] - DA[sc]).mean((0, 1, 2)).round(4).tolist()))
    SLOT_A = (0.5 * ENS + 0.5 * DA).astype(np.float32)
    SLOT_B = SLOT_A.copy()
    SLOT_B[..., 2:4] = (0.5 * ENS[..., 2:4] + 0.5 * DB[..., 2:4]).astype(np.float32)
    del DA, DB
    H0 = R.predict_h00(ns["h00_model"], d)
    coef = C17["coef"]
    P17 = R.assemble_coef([ENS, ZOO5, LGBR], coef, H0, tte)
    P18a = R.assemble_coef([SLOT_A, ZOO5, LGBR], coef, H0, tte)
    P18b = R.assemble_coef([SLOT_B, ZOO5, LGBR], coef, H0, tte)
    for P in (P17, P18a, P18b):
        assert np.isfinite(P[sc]).all()
    assert np.array_equal(P18a[..., :2], P18b[..., :2]), "C18b RH/T must equal C18a"
    rep["coef"] = coef

    files = {n: f"{OUT}/{n}.csv" for n in ("C17b_rebuilt", "C18a_rebuilt", "C18b")}
    for n, P in (("C17b_rebuilt", P17), ("C18a_rebuilt", P18a), ("C18b", P18b)):
        write_submission(P, tte, files[n])
    sample = pd.read_csv(find("sample_submission.csv"))
    c17, c18a, c18b = (pd.read_csv(files[n]) for n in ("C17b_rebuilt", "C18a_rebuilt", "C18b"))
    r17 = pd.read_csv(ref17)
    with zipfile.ZipFile(ref18) as z:
        assert z.namelist() == ["C18a.csv"], z.namelist()
        with z.open("C18a.csv") as fh:
            r18 = pd.read_csv(fh)

    def checks(c):
        num = c[VARS].to_numpy()
        return {"columns": list(c.columns) == list(sample.columns), "rows": len(c) == len(sample),
                "ids": bool(len(c) == len(sample) and (c["id"].values == sample["id"].values).all()),
                "finite": bool(np.isfinite(num).all()), "no_nan": not c.isna().any().any(),
                "RH_in_0_100": bool(c["RH"].between(0, 100).all()), "n_rows": int(len(c))}

    rep["checks_C18b"] = checks(c18b)
    rep["C17b_rebuilt_vs_C17b_csv"] = diff(c17, r17, VARS)
    rep["C18a_rebuilt_vs_C18a_zip"] = diff(c18a, r18, VARS)
    rep["C18b_vs_C18a_rebuilt"] = diff(c18b, c18a, VARS)
    rep["C18b_vs_C18a_zip"] = diff(c18b, r18, VARS)
    rep["C18b_vs_C17b_csv"] = diff(c18b, r17, VARS)
    rep["means"] = {n: {v: float(c[v].mean()) for v in VARS}
                    for n, c in (("C17b_csv", r17), ("C18a_zip", r18), ("C18a_rebuilt", c18a), ("C18b", c18b))}
    rep["sha256_csv"] = {n: sha256(f) for n, f in files.items()}
    rep["C18a_rebuilt_csv_equals_T52"] = rep["sha256_csv"]["C18a_rebuilt"] == C18A_CSV_SHA
    for k in ("C17b_rebuilt_vs_C17b_csv", "C18a_rebuilt_vs_C18a_zip", "C18b_vs_C18a_rebuilt"):
        print(k, json.dumps(rep[k]), flush=True)
    print("C18b checks:", rep["checks_C18b"], "| C18a csv equal to T52:", rep["C18a_rebuilt_csv_equals_T52"], flush=True)
    assert all(v for k, v in rep["checks_C18b"].items() if k != "n_rows"), rep["checks_C18b"]
    assert max(x["max_abs"] for x in rep["C17b_rebuilt_vs_C17b_csv"].values()) < 0.05, rep["C17b_rebuilt_vs_C17b_csv"]
    assert max(x["max_abs"] for x in rep["C18a_rebuilt_vs_C18a_zip"].values()) < 0.05, rep["C18a_rebuilt_vs_C18a_zip"]
    assert rep["C18b_vs_C18a_rebuilt"]["RH"]["max_abs"] == 0 and rep["C18b_vs_C18a_rebuilt"]["T"]["max_abs"] == 0

    zp = f"{OUT}/C18b.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.write(files["C18b"], arcname="C18b.csv")
    rep["sha256_zip"] = sha256(zp)
    m = rep["C18b_vs_C18a_rebuilt"]
    desc = ("C18a with the U and V channels of its U-Net slot = 0.5 ens20 + 0.5 mean of 3 full-data dual-grid nets Db "
            "(train/exp/t46/dualnet.py --keep-hours 0,1 --split full, seeds 0-2, T57); RH and T keep 0.5 ens20 + 0.5 Da "
            "(T52); zoo5, LGBr, per-variable weights and the 00 UTC model unchanged; validation: " + VAL
            + "; mean |C18b-C18a| U " + f"{m['U']['mean_abs']:.4f}, V {m['V']['mean_abs']:.4f} (RH, T identical)")
    rep["desc"] = desc
    json.dump({"desc": desc, "sha256_zip": rep["sha256_zip"], "sha256_csv": rep["sha256_csv"]["C18b"],
               "slot": "RH,T: 0.5 ens20 + 0.5 mean(T52Da_full_s0-2); U,V: 0.5 ens20 + 0.5 mean(T57Db_full_s0-2)",
               "coef": coef, "da": rep["da"], "db": rep["db"], "mean_abs_vs_C18a_rebuilt": m, "checks": rep["checks_C18b"]},
              open(f"{OUT}/C18b.json", "w"), indent=1, default=float)
    open(f"{OUT}/C18b.txt", "w").write(f"C18b: {desc} | csv sha256 {rep['sha256_csv']['C18b']} | zip sha256 {rep['sha256_zip']}\n")
    for f in files.values():
        os.remove(f)
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    json.dump(rep, open(f"{OUT}/t57_build.json", "w"), indent=1, default=float)
    print("DONE", rep["minutes"], "min | zip sha256", rep["sha256_zip"], flush=True)


if __name__ == "__main__":
    main()
