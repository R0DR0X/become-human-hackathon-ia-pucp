"""T14: 2-seed V1/VM table of the unet.py opt-in hypotheses against the matched W64-family baselines.

Baselines: the T10 matched pair (W64_lr1e3/_s1 on V1, B_vm/T10B_vm_s1 on VM, train/exp/out/) and the same-machine
Colab twins T14B_* (train/exp/out/t14/). Bar: 2-seed mean >= +0.003 on BOTH folds.

  python train/exp/t14_eval.py
"""
import json, os
import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
BASE = {"T10 pair": {"V1": ["W64_lr1e3", "W64_lr1e3_s1"], "VM": ["B_vm", "T10B_vm_s1"]},
        "T14 twins": {"V1": ["t14/T14B_v1_s0", "t14/T14B_v1_s1"], "VM": ["t14/T14B_vm_s0", "t14/T14B_vm_s1"]}}
HYP = {k: {"V1": [f"t14/T14{k}_v1_s0", f"t14/T14{k}_v1_s1"], "VM": [f"t14/T14{k}_vm_s0", f"t14/T14{k}_vm_s1"]}
       for k in ("HE", "XB", "LF4", "LF7")}
BAR = 0.003


def val(n):
    f = f"{D}/{n}.json"
    return json.load(open(f)).get("val_score") if os.path.exists(f) else None


def mean(ns):
    v = [val(n) for n in ns]
    return (float(np.mean(v)) if v and all(x is not None for x in v) else None), v


if __name__ == "__main__":
    base = {b: {f: mean(m[f])[0] for f in ("V1", "VM")} for b, m in BASE.items()}
    for b, m in BASE.items():
        print(f"baseline {b}: " + "  ".join(f"{f} {mean(m[f])[1]} mean {base[b][f]}" for f in ("V1", "VM")))
    out = {}
    for h, m in HYP.items():
        row = {}
        for f in ("V1", "VM"):
            mu, v = mean(m[f])
            row[f] = {"seeds": v, "mean": mu, **{f"delta_{b}": (mu - base[b][f] if mu is not None and base[b][f] is not None
                                                                 else None) for b in BASE}}
        row["pass_T10pair"] = all(row[f]["delta_T10 pair"] is not None and row[f]["delta_T10 pair"] >= BAR for f in ("V1", "VM"))
        out[h] = row
        print(f"{h:4s} " + "  ".join(f"{f}: {[None if x is None else round(x, 4) for x in row[f]['seeds']]} mean "
                                     f"{row[f]['mean'] and round(row[f]['mean'], 4)} d(T10) "
                                     f"{row[f]['delta_T10 pair'] and round(row[f]['delta_T10 pair'], 4)} d(twin) "
                                     f"{row[f]['delta_T14 twins'] and round(row[f]['delta_T14 twins'], 4)}"
                                     for f in ("V1", "VM")) + f"  pass={row['pass_T10pair']}")
    json.dump({"base": base, "hyp": out}, open(f"{D}/t14/t14_eval.json", "w"), indent=1)
