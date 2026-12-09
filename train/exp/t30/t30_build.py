"""T30: build the C16 candidates (pattern of train/exp/t29/t29_build.py) for variants that pass the T30 bar.

Test members (scored test rows only, out/t30/rows_full.npy): ens20 = mean of t12_pca.C1_MODELS test predictions (as
t29_build, not clipped before blending); zoo8_full = out/t29/zoo8_full_test.npy; base members m_<base>_full.npy and
deltas d_<base>_pc<k>_full.npy (pcz.py --fold full, fitted on all 2,935 training hours); S = s2_day8pc<k>_full.npy
(ctx2.py --fold full); 00 UTC model = out/t25/h00_full.npz with the C13h alphas.  The assembly is t30_eval.Fold.final
on the test arrays (0.60 ens + 0.40 Z, 00 UTC model, + c S at hours != 00, RH clip).
Check first: the same path with Z = zoo8_full and no S reproduces out/cands/C15a.csv within the 3-decimal rounding.
Then per candidate: columns, 646800 rows, ids, no NaN, RH in [0, 100]; writes <name>.csv/.zip/.txt/.json under
out/cands; refuses to overwrite.

  python train/exp/t30/t30_build.py --eval-json train/exp/out/t30/t30_eval.json --cand C16a=<variant> [...]
"""
import argparse, hashlib, json, os, sys, time, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "fam2"),
                os.path.join(HERE, "..", "t25"), os.path.join(HERE, "..", "t29")]
import numpy as np
import pandas as pd
from common import load, gfs_to_wrf, hours, find, write_submission, VARS
from t12_pca import C1_MODELS
import h00 as H
from t30_eval import Fold, BASES, lever1_specs, KS2, CS, W_ENS, W_ZOO

D = os.path.normpath(os.path.join(HERE, "..", "out"))
T30 = os.path.join(D, "t30")
CANDS = os.path.join(D, "cands")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def clipped(p):
    P = np.load(p).astype(np.float32)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


class TestFold(Fold):
    """Fold.final / zoo on the scored test rows (no truth)."""

    def __init__(self, d, alpha):
        tte = d["tte"]
        self.rows = np.load(f"{T30}/rows_full.npy")
        assert (hours(tte[self.rows]) % 3 == 0).all() and len(self.rows) == (hours(tte) % 3 == 0).sum()
        self.fold, self.t = "full", tte[self.rows]
        ens = None
        for n in C1_MODELS:
            assert json.load(open(f"{D}/{n}.json"))["args"]["split"] == "full", n
            x = np.load(f"{D}/{n}_test.npy")[self.rows].astype(np.float32)
            ens = x if ens is None else ens + x
        self.ens = ens / len(C1_MODELS)
        zrep = json.load(open(f"{D}/t29/zoo_full.json"))
        assert zrep["fold"] == "full" and zrep["n_fit"] == len(d["ttr"]), zrep
        self.zoo8 = clipped(f"{D}/t29/zoo8_full_test.npy")[self.rows]
        self.m0 = hours(self.t) == 0
        mdl = H.load_h00(f"{D}/t25/h00_full.npz")
        j0 = self.rows[self.m0]
        self.h00 = np.full_like(self.ens, np.nan)
        self.h00[self.m0] = H.predict_h00(mdl, d["Xte"][j0], gfs_to_wrf(d["Xte"][j0], d))
        self.alpha = alpha.astype(np.float32)
        self._base, self._delta, self._s2 = {}, {}, {}

    def base(self, b):
        if b not in self._base:
            self._base[b] = clipped(f"{T30}/m_{BASES[b]}_full.npy")
        return self._base[b]


def parse(v):
    """variant name -> (lever-1 spec or None, (k, c) or None)."""
    L1 = lever1_specs()
    L2 = {f"s2_pc{k}_c{c}": (k, c) for k in KS2 for c in CS}
    p = v.split("+")
    s1 = next((L1[x] for x in p if x in L1), None)
    s2 = next((L2[x] for x in p if x in L2), None)
    assert all(x in L1 or x in L2 for x in p) and len(p) == (s1 is not None) + (s2 is not None), v
    return s1, s2


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-json", default=os.path.join(T30, "t30_eval.json"))
    ap.add_argument("--cand", nargs="+", required=True, help="NAME=variant, NAME starting with C16")
    ap.add_argument("--check-only", action="store_true", help="only the C15a reproduction check")
    a = ap.parse_args()
    ev = {o["name"]: o for o in json.load(open(a.eval_json))["rows"]}
    todo = [c.split("=") for c in a.cand]
    for name, v in todo:
        assert name.startswith("C16") and v in ev and ev[v]["pass"], f"{name}={v}: not a passing T30 variant"
        for ext in (".csv", ".zip", ".txt", ".json"):
            assert not os.path.exists(f"{CANDS}/{name}{ext}"), f"{name}{ext} exists; write a new name"
    t0 = time.time()
    d = load()
    tte = d["tte"]
    alpha = np.load(f"{D}/t25/t25_eval_v2_coef.npz")["C13h|fitV1"][0, :, 2]
    fo = TestFold(d, alpha)
    sample = pd.read_csv(find("sample_submission.csv"))
    pos = {k: i for i, k in enumerate(tte)}
    parts = sample["id"].str.split("_", expand=True)
    ti, rr, cc_ = parts[0].map(pos).values, parts[1].astype(int).values, parts[2].astype(int).values

    def full(Qs):
        Q = np.full((len(tte), 70, 35, 4), np.nan, np.float32)
        Q[fo.rows] = Qs
        return Q

    def cmp(Q, csv):
        ref = pd.read_csv(csv)
        out = {}
        for k, v in enumerate(VARS):
            x = Q[ti, rr, cc_, k].astype(np.float64)
            dr = np.abs(x.round(3) - ref[v].values)
            out[v] = {"max_abs_rounded": float(dr.max()), "n_cells_diff": int((dr > 1e-6).sum()),
                      "max_abs_unrounded": float(np.abs(x - ref[v].values).max())}
        return out

    rep = {"C15a": cmp(full(fo.final()), f"{CANDS}/C15a.csv")}
    print("reproduction:", json.dumps(rep), flush=True)
    assert max(x["max_abs_rounded"] for x in rep["C15a"].values()) < 0.0011, rep
    assert max(x["max_abs_unrounded"] for x in rep["C15a"].values()) < 0.0006, rep
    if a.check_only:
        sys.exit(0)
    ref = pd.read_csv(f"{CANDS}/C15a.csv")
    for name, v in todo:
        s1, s2 = parse(v)
        Q = full(fo.final(spec=s1, s2=s2))
        out = f"{CANDS}/{name}.csv"
        write_submission(Q, tte, out)
        cc = pd.read_csv(out)
        checks = {"columns": list(cc.columns) == list(sample.columns), "rows": len(cc) == len(sample) == 646800,
                  "ids": bool((cc["id"].values == sample["id"].values).all()), "no_nan": not cc.isna().any().any(),
                  "RH_in_0_100": bool(cc["RH"].between(0, 100).all())}
        assert all(checks.values()), (name, checks)
        is00 = cc["id"].str[8:10].values == "00"
        diff = {u: {"mean_abs_00UTC": round(float(np.abs(cc[u].values[is00] - ref[u].values[is00]).mean()), 5),
                    "mean_abs_other": round(float(np.abs(cc[u].values[~is00] - ref[u].values[~is00]).mean()), 5),
                    "max_abs": round(float(np.abs(cc[u].values - ref[u].values).max()), 4)} for u in VARS}
        zp = f"{CANDS}/{name}.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            z.write(out, arcname=name + ".csv")
        s_csv, s_zip = sha(out), sha(zp)
        e = ev[v]
        val = " / ".join(f"{f} {e[f]['score']:.5f} ({e[f]['gain_vs_C15a']:+.5f} vs C15a analog, boot p5 "
                         f"{e[f]['boot_vs_C15a']['p5']:+.5f})" for f in ("V1", "VM"))
        what = []
        if s1 is not None:
            add, repl, k = s1
            what.append(f"zoo8 with {'+'.join(BASES[b] for b in add)} +PC{k} members added" if add else
                        f"zoo8 with {'+'.join(BASES[b] for b in repl)} replaced by their +PC{k} versions")
        if s2 is not None:
            what.append(f"+ {s2[1]} x whole-day GFS context stage (day8 PC{s2[0]}) at hours != 00")
        desc = (f"T30 variant {v}: {W_ENS:.2f} ens20 + {W_ZOO:.2f} zoo ({'; '.join(what)}), T25 00 UTC model with the "
                f"C13h alphas, RH clip; validation {val}")
        open(f"{CANDS}/{name}.txt", "w").write(f"{name}: {desc} | csv sha256 {s_csv} | zip sha256 {s_zip}\n")
        json.dump({"desc": desc, "variant": v, "eval_json": a.eval_json, "reproduction": rep, "checks": checks,
                   "abs_diff_vs_C15a": diff, "validation": {f: e[f] for f in ("V1", "VM")},
                   "sha256_csv": s_csv, "sha256_zip": s_zip}, open(f"{CANDS}/{name}.json", "w"), indent=1, default=float)
        print(name, v, "zip", s_zip, "csv", s_csv, checks, "\n  |cand - C15a|:", diff, flush=True)
        del Q, cc
    print(f"done {(time.time() - t0) / 60:.1f} min")
