"""T50 candidate build (private Kaggle CPU kernel bh-t50-build): reads t50_choice.json (bh-t50-val output) and the
test components (bh-t50-test output), checks that the C17b analog rebuilt from the components matches the C17b
reproduction of bh-t48-predict-cpu (submission.csv), then writes a zipped CSV for every variant that passed the T50
bar (and nothing else).  Never submits.

C17b test recipe (t41_build.py): ens20 not clipped, zoo5 / LGBr RH-clipped, per-variable weights, 00 UTC model with
the C17b alphas, final RH clip.  Clipped-semantics candidates (B, C, BC) follow it exactly with the lever's change;
raw candidates (A, AB, AC, ABC) blend the unclipped members and apply the censored-normal RH mean with (k, k0) fitted
on V1 + VM.

  python train/exp/t50/t50_build.py --out DIR [--names C18a ...]
"""
import argparse, json, os, sys, time, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t29"),
                os.path.join(HERE, "..", "t25")]
import numpy as np
import pandas as pd
import t50_lib as L
from common import load, hours, write_submission, find, VARS

CAND = {"A": "C18a", "B": "C18b", "C": "C18c", "AB": "C18ab", "AC": "C18ac", "BC": "C18bc", "ABC": "C18abc"}
DESC = {"A": "C17b blend of UNCLIPPED members + RH as the doubly-censored-normal mean on [0,100] (lever a)",
        "B": "C17b with zoo5 ridge slopes terrain-smoothed (Max-and-Smooth, lever b)",
        "C": "minimax-regret + shrinkage per-variable weights on [ens20, zoo5, LGBr, PFN, RFF] (lever c)",
        "AB": "levers a + b", "AC": "levers a + c", "BC": "levers b + c", "ABC": "levers a + b + c"}


def clip_rh(P):
    P = P.copy()
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", nargs="*", default=[], help="variants to build even if they failed (diagnostic only)")
    a = ap.parse_args()
    t0 = time.time()
    O = f"{a.out}/cands"
    os.makedirs(O, exist_ok=True)
    ch = json.load(open(L.find_input("t50_choice.json")))
    val = json.load(open(L.find_input("t50_val.json")))
    cdir = os.path.dirname(L.find_input("ens_r.npy"))
    c = lambda n: np.load(f"{cdir}/{n}.npy")
    ts = c("t").astype(str)
    d = load()
    tte = d["tte"]
    ms = hours(tte) % 3 == 0
    assert (tte[ms] == ts).all()
    ens_r, lgb, h0_r, R, s = c("ens_r"), c("lgb"), c("h0_r"), c("pfn_R"), c("s")

    def members(raw, zkey):
        zr, zc = c(f"zr_{zkey}"), c(f"zc_{zkey}")
        zc0 = c("zc_b0") if zkey != "b0" else zc
        zr0 = c("zr_b0") if zkey != "b0" else zr
        if raw:
            return [ens_r, zr, lgb, zr0 + R, c("rff_r")], h0_r
        return [ens_r, zc, clip_rh(lgb), clip_rh(zc0 + R), c("rff_c")], clip_rh(h0_r)

    def full(Q):
        P = np.full((len(tte), 70, 35, 4), np.nan, np.float32)
        P[ms] = Q
        return P

    W17p = np.c_[L.W17, np.zeros((4, 2))]
    sample = pd.read_csv(find("sample_submission.csv"))
    ref_csv = L.find_input("submission.csv")                  # bh-t48-predict-cpu: C17b reproduced on Kaggle
    ref = pd.read_csv(ref_csv)
    REF = clip_rh(L.materialize(*members(False, "b0"), W17p, L.ALPHA17, ts))
    write_submission(full(REF), tte, f"{O}/C17b_t50.csv")
    rb = pd.read_csv(f"{O}/C17b_t50.csv")
    rep = {"ref_csv": ref_csv, "C17b_rebuilt_vs_bh_t48": {v: {"max_abs": float(np.abs(rb[v] - ref[v]).max()),
                                                                 "mean_abs": float(np.abs(rb[v] - ref[v]).mean())}
                                                             for v in VARS}, "cands": {}}
    print("C17b rebuilt vs bh-t48:", json.dumps(rep["C17b_rebuilt_vs_bh_t48"]), flush=True)
    assert max(x["max_abs"] for x in rep["C17b_rebuilt_vs_bh_t48"].values()) < 0.05, rep
    os.remove(f"{O}/C17b_t50.csv")
    for name, v in ch["variants"].items():
        if not (v["pass"] or name in a.force):
            continue
        cn = CAND[name] + ("" if v["pass"] else "_FAILED_diag")
        mu = L.materialize(*members(v["raw"], v["zoo"]), np.array(v["W"]), L.ALPHA17, ts)
        if v["raw"]:
            Q = L.censor_rh(mu, s, ts, v["k_test"]["k"], v["k_test"]["k0"])
        else:
            Q = clip_rh(mu)
        out = f"{O}/{cn}.csv"
        write_submission(full(Q), tte, out)
        cc = pd.read_csv(out)
        checks = {"columns": list(cc.columns) == list(sample.columns), "rows": len(cc) == len(sample) == 646800,
                  "ids": bool((cc["id"].values == sample["id"].values).all()), "no_nan": not cc.isna().any().any(),
                  "RH_in_0_100": bool(cc["RH"].between(0, 100).all())}
        assert all(checks.values()), (cn, checks)
        diff = {x: {"mean_abs": round(float(np.abs(cc[x] - ref[x]).mean()), 5),
                    "max_abs": round(float(np.abs(cc[x] - ref[x]).max()), 4)} for x in VARS}
        zp = f"{O}/{cn}.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            z.write(out, arcname=cn + ".csv")
        os.remove(out)
        vv = val["rows"][name]
        desc = (f"{DESC[name]}; zoo {v['zoo']}" + (f" {ch['smooth']}" if v["zoo"] != "b0" else "")
                + (f"; k={v['k_test']['k']}, k0={v['k_test']['k0']}" if v["raw"] else "")
                + f"; validation gain vs C17b analog V1 {vv['V1']['gain']:+.5f} (p5 {vv['V1']['boot']['p5']:+.5f}), "
                  f"VM {vv['VM']['gain']:+.5f} (p5 {vv['VM']['boot']['p5']:+.5f})")
        rep["cands"][cn] = {"desc": desc, "sha256_zip": L.sha256(zp), "checks": checks, "abs_diff_vs_C17b": diff,
                            "W": v["W"], "raw": v["raw"], "zoo": v["zoo"], "k_test": v.get("k_test"),
                            "means_scored": dict(zip(VARS, Q.mean((0, 1, 2)).round(4).tolist()))}
        open(f"{O}/{cn}.txt", "w").write(f"{cn}: {desc} | zip sha256 {rep['cands'][cn]['sha256_zip']}\n")
        print(cn, json.dumps(rep["cands"][cn], default=float), flush=True)
    rep["minutes"] = round((time.time() - t0) / 60, 2)
    json.dump(rep, open(f"{a.out}/t50_build.json", "w"), indent=1, default=float)
    print("DONE", flush=True)
