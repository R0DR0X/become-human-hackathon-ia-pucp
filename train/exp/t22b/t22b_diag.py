"""T22b diagnostics at fixed weights (members as in t22b_eval.py, 00 UTC wind fix applied to every member):
  - day bootstrap (E6): resample validation days with replacement (2000 draws, seed 0) and report the distribution of
    the gain of ens/FBn3/X = (0.8 - wx, 0.2, wx) over the C11b fixed weights (0.8, 0.2, 0)
  - gain per scored hour and per variable (delta r = RMSE/C), and the share of days on which the blend is better
  python train/exp/t22b/t22b_diag.py --member LGBr --wx 0.10 0.15 --json train/exp/out/t22b/t22b_diag.json
"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "fam2"))
import numpy as np
from common import load, splits, gfs_to_wrf, hours, scored, C
from t8_eval import BASE, wind_map, apply_fix, mean_of
from fam_eval import member

OUT = os.path.join(HERE, "..", "out", "t22b")
TAG = {"V1": "v1", "VM": "vm"}

ap = argparse.ArgumentParser()
ap.add_argument("--member", default="LGBr")
ap.add_argument("--wx", nargs="+", type=float, default=[0.10, 0.15])
ap.add_argument("--json")
a = ap.parse_args()
if a.json:
    assert not os.path.exists(a.json), f"{a.json} exists"
d = load()
Xg = gfs_to_wrf(d["Xtr"], d)
t, Y = d["ttr"], d["Ytr"]
rng = np.random.default_rng(0)
res = {}
for fold in ("V1", "VM"):
    tr, va = splits(t)[fold]
    tv, Yv = t[va], Y[va]
    lin = wind_map(Xg, t, Y, tr, (0,))(Xg[va], tv)
    X = np.load(f"{OUT}/{a.member}_{TAG[fold]}_val.npy").astype(np.float32)
    X[..., 0] = np.clip(X[..., 0], 0, 100)
    Ps = [mean_of(BASE[fold]), member("FBn3", fold)[0], X]
    m = scored(tv)
    E = [(apply_fix(P, tv, lin, 0.5)[m].astype(np.float64) - Yv[m]) for P in Ps]
    del Ps, X
    ts, hs = tv[m], hours(tv[m])
    days = np.array([k[:8] for k in ts])
    ud, uh = np.unique(days), np.unique(hs)
    npx = 70 * 35
    # per (day or hour) x variable error Gram sums
    Gd = np.zeros((len(ud), 4, 3, 3)); Gh = np.zeros((len(uh), 4, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            s = (E[i] * E[j]).sum((1, 2))                                       # (n_hours, 4)
            for k, dd in enumerate(ud):
                Gd[k, :, i, j] = Gd[k, :, j, i] = s[days == dd].sum(0)
            for k, hh in enumerate(uh):
                Gh[k, :, i, j] = Gh[k, :, j, i] = s[hs == hh].sum(0)
    cnt_d = np.array([(days == dd).sum() * npx for dd in ud]); cnt_h = np.array([(hs == hh).sum() * npx for hh in uh])

    def r_of(Gs, cnt, w):
        w = np.asarray(w)
        return np.sqrt(np.einsum("i,...vij,j->...v", w, Gs, w) / cnt[..., None]) / C

    def sc(Gs, cnt, w):
        return 1 - r_of(Gs, cnt, w).mean(-1)
    w0 = [0.8, 0.2, 0.0]
    out = {}
    for wx in a.wx:
        w1 = [0.8 - wx, 0.2, wx]
        full = sc(Gd.sum(0), cnt_d.sum(), w1) - sc(Gd.sum(0), cnt_d.sum(), w0)
        bs = []
        for _ in range(2000):
            b = rng.integers(0, len(ud), len(ud))
            Gb, cb = Gd[b].sum(0), cnt_d[b].sum()
            bs.append(sc(Gb, cb, w1) - sc(Gb, cb, w0))
        bs = np.array(bs)
        per_day = sc(Gd, cnt_d, w1) - sc(Gd, cnt_d, w0)
        per_hour = {int(h): (r_of(Gh[k], cnt_h[k], w1) - r_of(Gh[k], cnt_h[k], w0)).round(5).tolist()
                    for k, h in enumerate(uh)}
        dr = (r_of(Gd.sum(0), cnt_d.sum(), w1) - r_of(Gd.sum(0), cnt_d.sum(), w0)).round(5).tolist()
        out[f"wx{wx:.2f}"] = {"gain_vs_C11b_fixed": float(full), "boot_p05": float(np.percentile(bs, 5)),
                              "boot_p50": float(np.percentile(bs, 50)), "boot_p95": float(np.percentile(bs, 95)),
                              "boot_share_gt_0.0015": float((bs >= 0.0015).mean()), "boot_share_gt_0": float((bs > 0).mean()),
                              "days_better": f"{int((per_day > 0).sum())}/{len(ud)}", "delta_r_per_var": dr,
                              "delta_r_per_hour_RH_T_U_V": per_hour}
        o = out[f"wx{wx:.2f}"]
        print(f"{fold} wx {wx:.2f}: gain {full:+.5f}  boot p05 {o['boot_p05']:+.5f} p50 {o['boot_p50']:+.5f} "
              f"p95 {o['boot_p95']:+.5f}  P(gain>=0.0015) {o['boot_share_gt_0.0015']:.2f}  days better {o['days_better']}  "
              f"dr {dr}")
        print("   per hour dr [RH,T,U,V]:", {h: v for h, v in per_hour.items()})
    res[fold] = out
    del E
if a.json:
    json.dump(res, open(a.json, "w"), indent=1)
