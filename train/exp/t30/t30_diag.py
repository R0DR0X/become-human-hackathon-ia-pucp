"""T30 diagnostics (not candidates, not pre-registered variants):
  (1) port check of lever 2: the second stage S (ctx2.py) added at c in {0.2, 0.4} on top of the OLD blend, the C13h
      analog (0.80 ens + 0.20 FBn3 + 00 UTC model), where Fable (T28) measured +0.001 to +0.002;
  (2) single-member scores of the base zoo members vs their domain-state (+PCk) versions (pcz.py).

  python train/exp/t30/t30_diag.py --json train/exp/out/t30/t30_diag.json
"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import numpy as np
from t30_eval import Fold, FOLDS, BASES, KS1, KS2, CS, OUTD, clipped, F
from common import load, score

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    assert not os.path.exists(a.json)
    alpha = np.load(f"{OUTD}/t25/t25_eval_v2_coef.npz")["C13h|fitV1"][0, :, 2]
    d = load()
    t22d = {o["name"]: o for o in json.load(open(f"{OUTD}/t22d/t22d_eval.json"))["rows"]}
    res = {}
    for f in FOLDS:
        fo = Fold(f, d, alpha)
        fb = clipped(f"{OUTD}/fam2/FBn3_{f.lower()}_val.npy")[fo.rows]

        def c13h(s2=None):
            B = 0.8 * fo.ens + 0.2 * fb
            B[fo.m0] = fo.alpha * fo.h00[fo.m0] + (1 - fo.alpha) * B[fo.m0]
            if s2 is not None:
                B += np.float32(s2[1]) * fo.s2(s2[0])
            B[..., 0] = np.clip(B[..., 0], 0, 100)
            return fo.stats(B)[1]

        ref = c13h()
        o = {"C13h_analog": ref[0], "C13h_analog_t22d": t22d["C13h_analog"]["fixed"][f]["score"], "s2_on_C13h": {}, "alone": {}}
        nd = fo.stats(fo.final())[0]["n"].sum(1)
        for k in KS2:
            for c in CS:
                e = c13h((k, c))
                o["s2_on_C13h"][f"pc{k}_c{c}"] = {"gain": e[0] - ref[0], "boot": F.paired_day_bootstrap(
                    e[2], ref[2], nd, k=10, draws=10000, seed=0)}
        for b in BASES:
            P = fo.base(b)
            o["alone"][BASES[b]] = score(P, fo.Y, fo.t)[0]
            for k in KS1:
                Q = P + fo.delta(b, k)
                Q[..., 0] = np.clip(Q[..., 0], 0, 100)
                o["alone"][f"{BASES[b]}_pc{k}"] = score(Q, fo.Y, fo.t)[0]
        o["alone"]["zoo8"] = score(fo.zoo8, fo.Y, fo.t)[0]
        res[f] = o
        print(f, "C13h analog", round(ref[0], 5), "(t22d", round(o["C13h_analog_t22d"], 5), ")")
        for n, v in o["s2_on_C13h"].items():
            print(f"  s2 on C13h {n}: {v['gain']:+.5f} (p5 {v['boot']['p5']:+.5f}, P>0 {v['boot']['P(diff>0)']:.2f})")
        print("  alone:", {n: round(v, 4) for n, v in o["alone"].items()}, flush=True)
    json.dump(res, open(a.json, "w"), indent=1, default=float)
