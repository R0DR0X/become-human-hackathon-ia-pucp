"""T9 lever 1 on V1: update extrapolation P_V1 + lam * (P_V1 - P_VM) on June, where P_VM are VM-trained (to Apr 30)
twins predicting June (out/t9/*_onV1.npy from t9_infer.py) and the delta uses only members that have a twin.

  .venv/bin/python train/exp/t9_extrap.py      # writes out/t9/t9_extrap.json
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import load, splits, hours, C, VARS
from t8_eval import BASE, mean_of, fmt, D

PAIRS = [("B_vm", "W64_lr1e3"), ("TH_vm", "TH_v1"), ("HD_vm", "HD_v1"), ("DO_vm", "DO_v1"),
         ("NL_vm", "NL_v1"), ("ALL_vm", "ALL_v1"), ("CL_vm", "CL_v1")]
d = load()
t, Y = d["ttr"], d["Ytr"]
va = splits(t)["V1"][1]
tv, Yv = t[va], Y[va]
hv = hours(tv)
R = {"pairs": PAIRS}
base15 = mean_of(BASE["V1"])
s15 = fmt(base15, Yv, tv)[0]
R["base15"] = s15


def delta(pairs):
    acc = 0
    for vm, v1 in pairs:
        acc = acc + np.load(f"{D}/{v1}_val.npy").astype(np.float32) - np.load(f"{D}/t9/{vm}_onV1.npy").astype(np.float32)
    return acc / len(pairs)


def smooth(Dl, kind):
    if kind == "raw":
        return Dl
    if kind == "domain":
        return np.broadcast_to(Dl.mean((0, 1, 2)), Dl.shape)
    if kind == "pixhour":
        ph = np.stack([Dl[hv == k].mean(0) for k in range(24)])
        return ph[hv]
    if kind == "pixel":
        return np.broadcast_to(Dl.mean(0), Dl.shape)


MASKS = {"all": [1, 1, 1, 1], "wind": [0, 0, 1, 1], "RH_T": [1, 1, 0, 0],
         "RH": [1, 0, 0, 0], "T": [0, 1, 0, 0], "U": [0, 0, 1, 0], "V": [0, 0, 0, 1]}
for tag, pairs in (("6pairs", PAIRS[:6]), ("7pairs", PAIRS)):
    Dl = delta(pairs)
    vm_ens = mean_of([p[1] for p in pairs]) - Dl          # VM twins on June
    R[f"{tag}_singles"] = dict(V1twins=fmt(mean_of([p[1] for p in pairs]), Yv, tv)[0], VMtwins_onJune=fmt(vm_ens, Yv, tv)[0],
                               delta_domain_mean=dict(zip(VARS, np.round(Dl.mean((0, 1, 2)), 3).tolist())))
    for basename, base in (("base15", base15), ("twinbase", mean_of([p[1] for p in pairs]))):
        s0 = fmt(base, Yv, tv)[0]
        res = R.setdefault(f"{tag}_{basename}", {"s0": s0})
        for kind in ("raw", "domain", "pixel", "pixhour"):
            Ds = smooth(Dl, kind)
            for mk, mv in MASKS.items():
                for lam in (0.25, 0.5, 0.75, 1.0):
                    P = base + lam * Ds * np.array(mv, np.float32)
                    P[..., 0] = np.clip(P[..., 0], 0, 100)
                    s, r = fmt(P, Yv, tv)
                    res[f"{kind}|{mk}|{lam}"] = dict(delta=round(s - s0, 5), r=r)

json.dump(R, open(f"{D}/t9/t9_extrap.json", "w"), indent=1, default=float)
print("base15", round(s15, 5))
for k in R:
    if k.endswith("singles"):
        print(k, R[k])
for k, res in R.items():
    if not isinstance(res, dict) or "s0" not in res:
        continue
    print(f"\n== {k} s0={res['s0']:.5f}")
    rows = [(kk, v["delta"]) for kk, v in res.items() if kk != "s0"]
    for kind in ("raw", "domain", "pixel", "pixhour"):
        for mk in MASKS:
            print(f"{kind:8s} {mk:5s} " + "  ".join(f"{res[f'{kind}|{mk}|{l}']['delta']:+.5f}" for l in (0.25, 0.5, 0.75, 1.0)))
    best = max(rows, key=lambda x: x[1])
    print("best", best, res[best[0]]["r"])
