"""T52 build (private Kaggle CPU kernel bh-t52-build): C17b rebuilt with the notebook pipeline, and C18a = C17b with
its U-Net slot replaced by 0.5 ens20 + 0.5 mean(Da seeds), everything else unchanged.  Never submits (S28).

Pipeline: the code cells of train/submission_notebook.ipynb (TARGET C17b, predict mode, the path that reproduced C17b
on Kaggle in bh-t48-predict-cpu, L84) are executed in one namespace up to, not including, the assembly cell
(section 8).  That leaves ENS (ens20, not clipped), ZOO5, LGBR, h00_model and the C17b recipe C17.  Then, with the
notebook's own R.assemble_coef and the stored C17b coefficients:
  C17b = assemble_coef([ENS,  ZOO5, LGBR], C17["coef"], H0, tte)       (= the notebook's section 8)
  C18a = assemble_coef([SLOT, ZOO5, LGBR], C17["coef"], H0, tte),  SLOT = 0.5 ENS + 0.5 DA
DA = float32 mean of the three T52Da_full_s{0,1,2}_test_scored.npy (dualnet.py --single-head --split full, kernel
output bh-t52-da; RH already clipped per seed by dualnet.py), placed on the scored test hours (the per-variable
weights, the 00 UTC model and its alphas only read the scored hours).  This is T47's slot (t47_eval.py:
"0.5 ens + 0.5 Y"), so the only difference between C18a and C17b is the slot.

Checks written to <out>/t52_build.json:
  - C17b rebuilt vs train/exp/out/cands/C17b.csv (private dataset bh-t52-c17bref, zip sha256 aa105b39...): max and
    mean |diff| per variable (expected: one float16 step of the U-Nets, as L84);
  - C18a: finite values, RH in [0, 100], columns / row count / ids equal to sample_submission.csv;
  - mean and max |C18a - C17b| per variable, against the rebuilt C17b and against C17b.csv.
Output: <out>/C18a.zip (arcname C18a.csv), C18a.txt, C18a.json.

  python train/exp/t52/t52_build.py --out /kaggle/working/out [--smoke]
--smoke: BH_SMOKE=1 notebook path (1 U-Net member) and, when the Da outputs are absent, DA := ENS (code-path check
only; the outputs are named *_smoke and no zip is written).
"""
import argparse, glob, hashlib, json, os, sys, time, zipfile
import numpy as np

C17B_ZIP_SHA = "aa105b3959b8ef4fcfa2d74f8fa741bbf23c8aad093248a8547624c2dac5dc20"
C17B_CSV_SHA = "d88716f0f752d3be7f8c6e6045c278186887175c7701c102903b33fe9e2061e5"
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

    # Da test predictions (inputs checked before the long notebook part)
    da_files = [one(f"T52Da_full_s{s}_test_scored.npy") for s in DA_SEEDS]
    if not all(da_files):
        assert a.smoke, f"missing Da outputs: {da_files}"
        da_files = None
    else:
        rep["da"] = {}
        for s, f in zip(DA_SEEDS, da_files):
            j = json.load(open(f.replace("_test_scored.npy", ".json")))
            assert j["args"]["split"] == "full" and j["args"]["single_head"] and j["args"]["seed"] == s, j["args"]
            assert j["model"] == "T47 dualnet --single-head" and j["at00"] == "model", j
            rep["da"][f"s{s}"] = {"file": f, "sha256": sha256(f), "params": j["params"], "loss_rows": j["loss_rows"],
                                  "minutes": j["minutes"], "final_loss": j["hist"][-1]["loss"],
                                  "args": {k: j["args"][k] for k in ("lags", "epochs", "width", "wc", "cc", "bs", "lr",
                                                                     "wd", "drop", "noise", "ema", "seed")}}
            pt = f.replace("_test_scored.npy", ".pt")
            rep["da"][f"s{s}"]["pt_bytes"] = os.path.getsize(pt) if os.path.exists(pt) else None
    ref_csv = one("C17b.csv")
    ref_zip = one("C17b.zip")
    if ref_csv:
        assert sha256(ref_csv) == C17B_CSV_SHA, "C17b.csv sha256 mismatch"
        REF = ref_csv
    else:
        assert ref_zip and sha256(ref_zip) == C17B_ZIP_SHA, f"C17b reference missing or wrong: {ref_zip}"
        REF = ref_zip
    rep["c17b_reference"] = REF

    nb = os.path.join("/kaggle/working/bh", "train", "submission_notebook.ipynb")
    ns = run_notebook_until_assembly(nb)
    R, d, ENS, ZOO5, LGBR, C17 = ns["R"], ns["d"], ns["ENS"], ns["ZOO5"], ns["LGBR"], ns["C17"]
    from common import write_submission, hours, find, VARS
    import pandas as pd
    tte = d["tte"]
    sc = hours(tte) % 3 == 0

    if da_files:
        seeds = [np.load(f).astype(np.float32) for f in da_files]
        for x in seeds:
            assert x.shape == (int(sc.sum()), 70, 35, 4) and np.isfinite(x).all(), x.shape
        Dm = np.mean(seeds, axis=0)
        rep["da_diag"] = {
            "seed_means_scored": {f"s{s}": dict(zip(VARS, x.mean((0, 1, 2)).round(4).tolist())) for s, x in zip(DA_SEEDS, seeds)},
            "mean_abs_seed_vs_seedmean": dict(zip(VARS, np.mean([np.abs(x - Dm).mean((0, 1, 2)) for x in seeds], 0).round(4).tolist())),
            "mean_abs_da_vs_ens20": dict(zip(VARS, np.abs(Dm - ENS[sc]).mean((0, 1, 2)).round(4).tolist())),
        }
        del seeds
    else:
        Dm = ENS[sc].copy()
        rep["da_diag"] = "smoke: DA := ENS"
    DA = np.full_like(ENS, np.nan)
    DA[sc] = Dm
    SLOT = (0.5 * ENS + 0.5 * DA).astype(np.float32)
    rep["ens20_means_scored"] = dict(zip(VARS, ENS[sc].mean((0, 1, 2)).round(4).tolist()))

    H0 = R.predict_h00(ns["h00_model"], d)
    coef = C17["coef"]
    P17 = R.assemble_coef([ENS, ZOO5, LGBR], coef, H0, tte)
    P18 = R.assemble_coef([SLOT, ZOO5, LGBR], coef, H0, tte)
    rep["coef"] = coef
    for P in (P17, P18):
        assert np.isfinite(P[sc]).all()
    rep["array_mean_abs_C18a_minus_C17b_scored"] = dict(zip(VARS, np.abs(P18[sc] - P17[sc]).mean((0, 1, 2)).round(5).tolist()))

    f17, f18 = f"{OUT}/C17b_rebuilt{sfx}.csv", f"{OUT}/C18a{sfx}.csv"
    write_submission(P17, tte, f17)
    write_submission(P18, tte, f18)
    sample = pd.read_csv(find("sample_submission.csv"))
    c17, c18, ref = pd.read_csv(f17), pd.read_csv(f18), pd.read_csv(REF)

    def checks(c):
        num = c[VARS].to_numpy()
        return {"columns": list(c.columns) == list(sample.columns), "rows": len(c) == len(sample),
                "ids": bool(len(c) == len(sample) and (c["id"].values == sample["id"].values).all()),
                "finite": bool(np.isfinite(num).all()), "no_nan": not c.isna().any().any(),
                "RH_in_0_100": bool(c["RH"].between(0, 100).all()), "n_rows": int(len(c))}

    rep["checks_C18a"] = checks(c18)
    rep["checks_C17b_rebuilt"] = checks(c17)
    rep["checks_C17b_reference"] = checks(ref)
    rep["C17b_rebuilt_vs_C17b_csv"] = diff(c17, ref, VARS)
    rep["C18a_vs_C17b_rebuilt"] = diff(c18, c17, VARS)
    rep["C18a_vs_C17b_csv"] = diff(c18, ref, VARS)
    rep["means"] = {n: {v: float(c[v].mean()) for v in VARS} for n, c in (("C17b_csv", ref), ("C17b_rebuilt", c17), ("C18a", c18))}
    rep["sha256_csv"] = {"C17b_rebuilt": sha256(f17), "C18a": sha256(f18)}
    print("C17b rebuilt vs C17b.csv:", json.dumps(rep["C17b_rebuilt_vs_C17b_csv"]), flush=True)
    print("C18a vs C17b rebuilt:", json.dumps(rep["C18a_vs_C17b_rebuilt"]), flush=True)
    print("C18a checks:", rep["checks_C18a"], flush=True)
    assert all(v for k, v in rep["checks_C18a"].items() if k != "n_rows"), rep["checks_C18a"]
    if not a.smoke:
        assert max(x["max_abs"] for x in rep["C17b_rebuilt_vs_C17b_csv"].values()) < 0.05, rep["C17b_rebuilt_vs_C17b_csv"]
        zp = f"{OUT}/C18a.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            z.write(f18, arcname="C18a.csv")
        rep["sha256_zip"] = sha256(zp)
        mabs = rep["C18a_vs_C17b_rebuilt"]
        desc = ("C17b with its U-Net slot = 0.5 ens20 + 0.5 mean of 3 full-data dual-grid nets Da "
                "(train/exp/t46/dualnet.py --single-head --split full, seeds 0-2, T52); zoo5, LGBr, per-variable "
                "weights RH .55/.45/0 T .40/.45/.15 U .55/.30/.15 V .55/.35/.10 and the 00 UTC model unchanged; "
                "validation (T51 3-seed Da analog) +0.00170 V1 / +0.00113 VM vs C17b; mean |C18a-C17b| "
                + ", ".join(f"{v} {mabs[v]['mean_abs']:.4f}" for v in VARS))
        rep["desc"] = desc
        json.dump({"desc": desc, "sha256_zip": rep["sha256_zip"], "sha256_csv": rep["sha256_csv"]["C18a"],
                   "slot": "0.5 ens20 + 0.5 mean(T52Da_full_s0, s1, s2)", "coef": coef, "da": rep.get("da"),
                   "mean_abs_vs_C17b_rebuilt": mabs, "checks": rep["checks_C18a"]},
                  open(f"{OUT}/C18a.json", "w"), indent=1)
        open(f"{OUT}/C18a.txt", "w").write(f"C18a: {desc} | csv sha256 {rep['sha256_csv']['C18a']} | zip sha256 {rep['sha256_zip']}\n")
    os.remove(f17)
    os.remove(f18)
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    json.dump(rep, open(f"{OUT}/t52_build{sfx}.json", "w"), indent=1, default=float)
    print("DONE", rep["minutes"], "min", flush=True)


if __name__ == "__main__":
    main()
