"""T22a: detailed check of the AnEnR member (bag.py) as a drop-in replacement of FBn3 in the C11b blend.

Blends (all followed by the 00 UTC wind fix, alpha 0.5, fitted on the fold's training hours, as T21):
  ref    : (1 - w) ens + w FBn3                       (C11b analog)
  cand   : (1 - w) ens + w AnEnR                      (FBn3 replaced by FBn3 + analog residual correction)
  ctrl   : (1 - w) ens + w hmean                      (control: per-hour mean residual instead of analogs)
  3mem   : (1 - wf - wa) ens + wf FBn3 + wa AnEnR     (T21 3-member cross-fit, both weights from the other fold)
at w = 0.20 (the C11b build weight, nothing fitted) and at w fitted on the other fold (T21).  Per fold: score, r per
variable, gain split into 00 UTC vs the other scored hours, and a day bootstrap (2000 resamples of the validation
days, seed 0) of the gain cand - ref at w 0.20.

  python train/exp/t22a/eval_bag.py --vm VMfwd --json train/exp/out/t22a/eval_bag_VMfwd.json
"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from lib import Data, Fold, OUT, C, scores, grid, hours

W1 = np.round(np.arange(0, 1.0001, 0.01), 2)


def sse_parts(E, t):
    """Per-variable SSE split by (00 UTC, other) and per day: returns dict of arrays."""
    h = hours(t)
    days = np.array([k[:8] for k in t])
    ud = np.unique(days)
    per_day = np.stack([(E[days == dd].astype(np.float64) ** 2).sum((0, 1, 2)) for dd in ud])     # (nd, 4)
    return {"h00": (E[h == 0].astype(np.float64) ** 2).sum((0, 1, 2)),
            "oth": (E[h != 0].astype(np.float64) ** 2).sum((0, 1, 2)), "day": per_day, "n": E[..., 0].size,
            "nday": np.array([(days == dd).sum() * 70 * 35 for dd in ud])}


def sc(sse, n):
    return 1 - (np.sqrt(sse / n) / C).mean()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vm", default="VMfwd", choices=["VMfwd", "VM"])
    ap.add_argument("--json")
    a = ap.parse_args()
    D = Data()
    res, Gs, Fs = {}, {}, {}
    for f, tag in (("V1", "v1"), ("VM", a.vm.lower())):
        Fo = Fold(D, f)
        Pa = np.load(f"{OUT}/AnEnR_{tag}_val.npy").astype(np.float32)
        Ph = np.load(f"{OUT}/hmean_{tag}_val.npy").astype(np.float32)
        Ea, Eh = Fo.err(Pa), Fo.err(Ph)
        Gs[f] = Fo.gram([Ea, Eh])                                             # [ens, FBn3, AnEnR, hmean]
        Fs[f] = (Fo, Ea, Eh)
    for f, o in (("V1", "VM"), ("VM", "V1")):
        Fo, Ea, Eh = Fs[f]
        G, Go = Gs[f], Gs[o]
        sub = lambda G, ix: G[:, ix][:, :, ix]
        r = {}
        wo = {}
        for name, ix in (("ref", [0, 1]), ("cand", [0, 2]), ("ctrl", [0, 3])):
            s_o = scores(sub(Go, ix), W1[:, None])
            wo[name] = float(W1[s_o.argmax()])
            r[name] = {"w_from_other": wo[name], "score_xfit": float(scores(sub(G, ix), np.array([[wo[name]]]))[0]),
                       "score_w0.20": float(scores(sub(G, ix), np.array([[0.20]]))[0]),
                       "score_at_ref_w": float(scores(sub(G, ix), np.array([[wo["ref"]]]))[0])}
        W2 = grid(2)
        w3 = W2[scores(sub(Go, [0, 1, 2]), W2).argmax()]
        r["3mem"] = {"w_from_other[FBn3,AnEnR]": w3.round(2).tolist(),
                     "score_xfit": float(scores(sub(G, [0, 1, 2]), w3[None])[0])}
        for k in ("cand", "ctrl"):
            r[k]["delta_w0.20"] = r[k]["score_w0.20"] - r["ref"]["score_w0.20"]
            r[k]["delta_xfit"] = r[k]["score_xfit"] - r["ref"]["score_xfit"]
            r[k]["delta_at_ref_w"] = r[k]["score_at_ref_w"] - r["ref"]["score_xfit"]
        r["3mem"]["delta_xfit"] = r["3mem"]["score_xfit"] - r["ref"]["score_xfit"]
        # error fields at w 0.20 for the split and the bootstrap
        ts = Fo.tv[Fo.sm]
        Eref = 0.8 * Fo.E[0] + 0.2 * Fo.E[1]
        Ecand = 0.8 * Fo.E[0] + 0.2 * Ea
        pr, pc = sse_parts(Eref, ts), sse_parts(Ecand, ts)
        n = pr["n"]
        r["w0.20_detail"] = {
            "r_ref": (np.sqrt((pr["h00"] + pr["oth"]) / n) / C).round(4).tolist(),
            "r_cand": (np.sqrt((pc["h00"] + pc["oth"]) / n) / C).round(4).tolist(),
            "gain_only_00UTC_replaced": float(sc(pc["h00"] + pr["oth"], n) - sc(pr["h00"] + pr["oth"], n)),
            "gain_only_other_hours_replaced": float(sc(pr["h00"] + pc["oth"], n) - sc(pr["h00"] + pr["oth"], n))}
        rng = np.random.default_rng(0)
        nd = len(pr["day"])
        bs = []
        for _ in range(2000):
            ii = rng.integers(0, nd, nd)
            nn = pr["nday"][ii].sum()
            bs.append(sc(pc["day"][ii].sum(0), nn) - sc(pr["day"][ii].sum(0), nn))
        bs = np.array(bs)
        r["w0.20_detail"]["day_bootstrap_gain"] = {"mean": float(bs.mean()), "p05": float(np.quantile(bs, 0.05)),
                                                   "p95": float(np.quantile(bs, 0.95)), "P(gain<0)": float((bs < 0).mean()),
                                                   "days": int(nd)}
        dd = np.array([sc(pc["day"][i], pr["nday"][i]) - sc(pr["day"][i], pr["nday"][i]) for i in range(nd)])
        r["w0.20_detail"]["days_better"] = f"{int((dd > 0).sum())}/{nd}"
        res[f] = r
        print(f, json.dumps(r, default=float), flush=True)
    if a.json:
        assert not os.path.exists(a.json), a.json
        json.dump({"vm_pool": a.vm, "folds": res}, open(a.json, "w"), indent=1, default=float)
