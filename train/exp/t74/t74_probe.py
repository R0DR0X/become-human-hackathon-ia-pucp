"""T74 probe (private Kaggle CPU kernel bh-t74-probe; odd/tasks/model-iteration.md T74, S36).  GFS-only diagnostics,
no WRF target and no score is read, so it runs before PREREG.md is written:

  1. calendar: training / test days, hours per day, hourly continuity (is X(c-1), X(c-2) present at c = 06, 12, 18?)
  2. seam check: RMS over the WRF domain of the interpolated-GFS second difference X(h) - 2 X(h-1) + X(h-2) for every
     hour h of the day, per variable (training and test), so stitched GFS cycles show as peaks at 06 / 12 / 18 UTC
  3. dry tail: daily domain-mean interpolated GFS RH; driest ~15 % of training days in runs of >= 2 consecutive days
     (t74_lib.dry_tail), 1-day buffers; overlap with the V2 validation window (Jun 16-30); test-day anomalies

  python train/exp/t74/t74_probe.py --out DIR
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t29")]
import numpy as np
import zoo
import t74_lib as T
from common import hours

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    ctx = zoo.Context()
    d, ntr = ctx.d, ctx.ntr
    res = {}
    for part, t in (("train", d["ttr"]), ("test", d["tte"])):
        day = np.array([s[:8] for s in t])
        u, n = np.unique(day, return_counts=True)
        res[f"{part}_calendar"] = {"n_rows": len(t), "n_days": len(u), "first": str(t[0]), "last": str(t[-1]),
                                   "days_not_24h": {str(x): int(c) for x, c in zip(u, n) if c != 24}}
    # 2. seam check on the interpolated GFS (WRF domain)
    seam = {}
    for part, sl in (("train", slice(0, ntr)), ("test", slice(ntr, len(ctx.t)))):
        t = ctx.t[sl]
        G = ctx.G[sl]
        ok, j = T.second_difference(t, G)               # (n, 2450, 4), rows without h-1 / h-2 of the same day -> nan
        hh = hours(t)
        rms = {}
        for h in range(24):
            m = (hh == h) & ok
            rms[h] = (np.sqrt(np.nanmean(j[m] ** 2, axis=(0, 1))).round(4).tolist() if m.any() else None)
        seam[part] = {"rms_by_hour": rms, "n_valid_by_hour": {h: int(((hh == h) & ok).sum()) for h in range(24)}}
        other = [h for h in range(2, 24) if h not in T.CYCLES and rms[h] is not None]
        seam[part]["ratio_cycle_vs_other_median"] = {
            int(c): (np.array(rms[c]) / np.median(np.array([rms[h] for h in other]), 0)).round(2).tolist()
            for c in T.CYCLES}
    res["seam"] = seam
    # 3. dry tail
    dm = T.daily_domain_mean_rh(ctx.G, ctx.t)
    tr_days = sorted(set(s[:8] for s in d["ttr"]))
    te_days = sorted(set(s[:8] for s in d["tte"]))
    rh_tr = np.array([dm[x] for x in tr_days])
    hold, buf, info = T.dry_tail(tr_days, rh_tr)
    v2 = [x for x in tr_days if x >= "20240616"]
    res["dry_tail"] = {**info, "held_out": hold, "buffers": buf, "n_train_days": len(tr_days),
                       "share_in_V2_window": float(np.mean([x >= "20240616" for x in hold])),
                       "jaccard_with_V2": len(set(hold) & set(v2)) / len(set(hold) | set(v2)),
                       "collapses_to_V2": T.collapses(hold)}
    rest = [i for i, x in enumerate(tr_days) if x not in hold and x not in buf]
    mu, sd = rh_tr[rest].mean(), rh_tr[rest].std()
    res["dry_tail"]["anomaly_held_out_vs_rest"] = {x: round(float((dm[x] - mu) / sd), 3) for x in hold}
    mu_a, sd_a = rh_tr.mean(), rh_tr.std()
    res["daily_rh"] = {"train": {x: round(float(dm[x]), 3) for x in tr_days},
                       "test": {x: round(float(dm[x]), 3) for x in te_days},
                       "train_mean_sd": [float(mu_a), float(sd_a)], "train_min_max": [float(rh_tr.min()), float(rh_tr.max())],
                       "test_anomaly_vs_all_train": {x: round(float((dm[x] - mu_a) / sd_a), 3) for x in te_days},
                       "n_test_below_train_min": int(sum(dm[x] < rh_tr.min() for x in te_days))}
    res["minutes"] = round((time.time() - t0) / 60, 2)
    json.dump(res, open(f"{a.out}/t74_probe.json", "w"), indent=1, default=float)
    print("SEAM train ratio", json.dumps(seam["train"]["ratio_cycle_vs_other_median"]),
          "| test", json.dumps(seam["test"]["ratio_cycle_vs_other_median"]), flush=True)
    print("DRY", json.dumps({k: v for k, v in res["dry_tail"].items() if k not in ("anomaly_held_out_vs_rest",)}),
          flush=True)
    print("DONE", res["minutes"], "min", flush=True)
