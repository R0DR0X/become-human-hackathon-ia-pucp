"""T10: 2-seed V1/VM comparison of the hypotheses against the matching W64-family baselines, plus ensemble analogs.

  python train/exp/t10_eval.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
BASE = {"V1": ["W64_lr1e3", "W64_lr1e3_s1"], "VM": ["B_vm", "T10B_vm_s1"]}
HYP = {"H1 SWA": {"V1": ["T10SWA_v1_s0", "T10SWA_v1_s1"], "VM": ["T10SWA_vm_s0", "T10SWA_vm_s1"]},
       "H2 W96": {"V1": ["T10W96_v1_s0", "T10W96_v1_s1"], "VM": ["T10W96_vm_s0", "T10W96_vm_s1"]}}


def js(n):
    f = f"{D}/{n}.json"
    return json.load(open(f)) if os.path.exists(f) else None


def val(n):
    r = js(n)
    return r.get("val_score") if r else None


if __name__ == "__main__":
    for fold in ("V1", "VM"):
        b = [val(n) for n in BASE[fold]]
        print(f"== {fold} baseline {BASE[fold]}: {b}  mean {np.mean([x for x in b if x is not None]):.4f}")
        for h, m in HYP.items():
            v = [val(n) for n in m[fold]]
            ok = [x for x in v if x is not None]
            line = f"  {h}: {v}"
            if ok:
                line += f"  mean {np.mean(ok):.4f}  delta {np.mean(ok) - np.mean([x for x in b if x is not None]):+.4f}"
            paired = [js(n).get("base_val") for n in m[fold] if js(n) and "base_val" in js(n)]
            if paired:
                line += f"  | paired base {[round(x, 4) for x in paired]} mean {np.mean(paired):.4f}" \
                        f" paired delta {np.mean(ok) - np.mean(paired):+.4f}"
                line += "  raw " + str([round(js(n)["raw_val"], 4) for n in m[fold] if js(n)])
                line += "  swa curve " + str([[(h_["ep"], round(h_["swa_val"], 4)) for h_ in js(n)["hist"] if "swa_val" in h_]
                                                for n in m[fold] if js(n)])
            print(line)
            for n in m[fold]:
                r = js(n)
                if r:
                    print(f"     {n}: {r.get('val_rmse')} {r.get('minutes', 0):.1f} min")
