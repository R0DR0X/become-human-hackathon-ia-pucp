"""T37 diagnostic (not pre-registered, never a candidate): the zoo-weight bracket of zoo8 alone, so that the
pre-registered all-in bracket (t37_eval.py all_w*) can be read net of the weight shift.

  (0.90 - wz) ens + wz zoo8 + 0.10 LGBr, wz = 0.30, 0.45, vs the C15c analog; and all_w<wz> minus zoo8_w<wz>
  python train/exp/t37/t37_diag.py --json train/exp/out/t37/t37_diag.json
"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import t37_eval as E
from t37_eval import F, load, splits, hours, mean_of, BASE, clipped, expand, weights, OUTD, NAMES, NEW, FOLDS

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    assert not os.path.exists(a.json)
    A13 = np.load(f"{OUTD}/t25/t25_eval_v2_coef.npz")["C13h|fitV1"][0, :, 2]
    combos = {"C15c_analog": weights(0.55, [], 0.35)}
    for wz in E.WZ:
        combos[f"zoo8_w{wz:.2f}"] = weights(round(0.90 - wz, 2), [], wz)
        combos[f"all_w{wz:.2f}"] = weights(round(0.90 - wz, 2), NEW, wz)
    Gz = np.zeros((8, 4, len(NAMES) + 1, len(NAMES) + 1))
    C = {k: F.fit_coef(Gz, 1.0, len(NAMES), True, "shared", alpha=tuple(A13), w_fixed=w)[0] for k, w in combos.items()}
    d = load()
    out = {}
    for fold in FOLDS:
        tr, va = splits(d["ttr"])[fold]
        tv, Yv = d["ttr"][va], d["Ytr"][va]
        ms = hours(tv) % 3 == 0
        Ps = [mean_of(BASE[fold]), clipped(f"{OUTD}/t29/zoo8_{fold}.npy"),
              clipped(f"{OUTD}/t22b/LGBr_{fold.lower()}_val.npy")]
        Ps += [expand(f"{OUTD}/t37/m_{x}_{fold}.npy", len(tv), ms) for x in NEW]
        st = F.fold_stats(Ps, Yv, tv, h00=np.load(f"{OUTD}/t25/H00_{fold}_val.npy").astype(np.float32))
        del Ps
        ev = {k: F.evaluate(st, c) for k, c in C.items()}
        ref = ev["C15c_analog"][0]
        nd = st["n"].sum(1)
        o = {k: {"gain_vs_C15c": v[0] - ref} for k, v in ev.items()}
        for wz in E.WZ:
            k, z = f"all_w{wz:.2f}", f"zoo8_w{wz:.2f}"
            o[k]["gain_vs_zoo8_same_weight"] = ev[k][0] - ev[z][0]
            o[k]["boot_vs_zoo8_same_weight"] = F.paired_day_bootstrap(ev[k][2], ev[z][2], nd, k=10, draws=10000, seed=0)
        out[fold] = o
    json.dump(out, open(a.json, "w"), indent=1, default=float)
    for f in FOLDS:
        for k, v in out[f].items():
            b = v.get("boot_vs_zoo8_same_weight")
            print(f, f"{k:12s} vs C15c {v['gain_vs_C15c']:+.5f}" + (
                f"  vs zoo8 same w {v['gain_vs_zoo8_same_weight']:+.5f} (p5 {b['p5']:+.5f}, P>0 {b['P(diff>0)']:.3f})"
                if b else ""))
