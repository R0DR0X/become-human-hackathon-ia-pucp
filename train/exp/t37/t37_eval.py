"""T37: pre-registered fixed-weight blends with the new zoo members (zoo37.py), judged on V1 (June) and VM (May) with the
T25 fitter against the C15c analog (0.55 ens + 0.35 zoo8 + 0.10 LGBr, then the 00 UTC model with the C13h alphas).

Members per fold (validation predictions, RH clipped per member):
  ens  = t8_eval.BASE[fold] U-Net mean      zoo8 = out/t29/zoo8_{V1,VM}.npy      LGBr = out/t22b/LGBr_{v1,vm}_val.npy
  new  = out/t37/m_<name>_{V1,VM}.npy (float16, scored hours only)            h00  = out/t25/H00_{V1,VM}_val.npy
  final(h != 00) = w . P        final(00 UTC) = alpha_v h00 + (1 - alpha_v) w . P        (then RH clip)
alpha = the C13h alphas (out/t25/t25_eval_v2_coef.npz 'C13h|fitV1'), identical on both folds: nothing is fitted.
Pre-registered combinations (zoo = equal mean of its members, zoo8 counts as its 8 members):
  C15c_analog                 0.55 ens + 0.35 zoo8 + 0.10 LGBr
  add_<x> (zoo9)              0.55 ens + 0.35 (8 zoo8 + x) / 9 + 0.10 LGBr                 for each new member x
  all_w<wz> (zoo8 + all new)  (0.90 - wz) ens + wz (8 zoo8 + sum new) / (8 + n_new) + 0.10 LGBr,  wz = 0.30, 0.35, 0.45
Per combination and fold: score, r = RMSE / C per variable, gain vs the C15c analog (total, per variable, 00 UTC /
other hours), paired day bootstrap (10 days without replacement, 1e4 draws, seed 0) mean / p5 / P>0, gains per 5-day
block.  Pass bar (T37): gain >= +0.0015 on both folds and bootstrap p5 > 0 on both folds.
Checks: C15c analog = t29_eval.json C15c; Gram vs a materialized prediction for all_w0.35.

  python train/exp/t37/t37_eval.py --json train/exp/out/t37/t37_eval.json
"""
import argparse, json, os, resource, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t25"),
                os.path.join(HERE, "..", "t29")]
import numpy as np
from common import load, splits, hours, score
from t8_eval import BASE, mean_of
import fitter as F
from zoo37 import MEMBERS

OUTD = os.path.normpath(os.path.join(HERE, "..", "out"))
FOLDS = ("V1", "VM")
NEW = list(MEMBERS)
NAMES = ["ens", "zoo8", "LGBr"] + NEW
BAR, BAR_P5 = 0.0015, 0.0
WZ = (0.30, 0.35, 0.45)


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def clipped(p):
    P = np.load(p).astype(np.float32)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def expand(p, n, ms):
    """Member stored as float16 at the scored hours only -> (n, 70, 35, 4) float32, NaN at the other hours."""
    x = np.load(p)
    assert x.shape == (ms.sum(), 70, 35, 4), (p, x.shape)
    P = np.full((n, 70, 35, 4), np.nan, np.float32)
    P[ms] = x.astype(np.float32)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def weights(ens, zoo_new, wz, lgb=0.10):
    """Weight vector on NAMES: zoo = equal mean of zoo8's 8 members and the listed new members."""
    w = dict.fromkeys(NAMES, 0.0)
    nz = 8 + len(zoo_new)
    w["ens"], w["LGBr"], w["zoo8"] = ens, lgb, wz * 8 / nz
    for x in zoo_new:
        w[x] = wz / nz
    return [w[k] for k in NAMES]


COMBOS = {"C15c_analog": weights(0.55, [], 0.35)}
for x in NEW:
    COMBOS[f"add_{x}"] = weights(0.55, [x], 0.35)
for wz in WZ:
    COMBOS[f"all_w{wz:.2f}"] = weights(round(0.90 - wz, 2), NEW, wz)
REF = "C15c_analog"


def blocks(sse, nd, days, size=5):
    out = []
    for a in range(0, len(days), size):
        s, n = sse[a:a + size].sum(0), nd[a:a + size].sum()
        out.append((days[a], days[min(a + size, len(days)) - 1], 1 - float((np.sqrt(s / n) / F.CNORM).mean())))
    return out


def hybrid(C_a, C_b):
    C = C_b.copy()
    C[0] = C_a[0]
    return C


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    COEF_NPZ = a.json.replace(".json", "_coef.npz")
    assert not os.path.exists(a.json) and not os.path.exists(COEF_NPZ), f"{a.json} exists"
    t0 = time.time()
    A13 = np.load(f"{OUTD}/t25/t25_eval_v2_coef.npz")["C13h|fitV1"][0, :, 2]
    COEF = {}
    for k, w in COMBOS.items():
        assert abs(sum(w) - 1) < 1e-12, k
        Gz = np.zeros((8, 4, len(NAMES) + 1, len(NAMES) + 1))
        Cf, _ = F.fit_coef(Gz, 1.0, len(NAMES), True, "shared", alpha=tuple(A13), w_fixed=w)
        assert np.allclose(Cf.sum(-1), 1) and np.allclose(Cf[1:, :, :-1], w) and np.allclose(Cf[0, :, -1], A13)
        COEF[k] = Cf
    d = load()
    t, Y = d["ttr"], d["Ytr"]
    ST, alone, gram_check = {}, {}, {}
    for fold in FOLDS:
        tr, va = splits(t)[fold]
        tv, Yv = t[va], Y[va]
        ms, m0 = hours(tv) % 3 == 0, hours(tv) == 0
        Ps = [mean_of(BASE[fold]), clipped(f"{OUTD}/t29/zoo8_{fold}.npy"),
              clipped(f"{OUTD}/t22b/LGBr_{fold.lower()}_val.npy")]
        Ps += [expand(f"{OUTD}/t37/m_{x}_{fold}.npy", len(tv), ms) for x in NEW]
        H0 = np.load(f"{OUTD}/t25/H00_{fold}_val.npy").astype(np.float32)
        for P in Ps:
            assert P.shape == Yv.shape and np.isfinite(P[ms]).all(), fold
        assert np.isfinite(H0[m0]).all()
        ST[fold] = F.fold_stats(Ps, Yv, tv, h00=H0)
        alone[fold] = {n: score(P, Yv, tv)[0] for n, P in zip(NAMES, Ps)}
        w = np.array(COMBOS["all_w0.35"], np.float32)
        B = sum(w[i] * Ps[i] for i in range(len(Ps)) if w[i] > 0)
        Q = B.copy()
        Q[m0] = A13.astype(np.float32) * H0[m0] + (1 - A13).astype(np.float32) * B[m0]
        Q[..., 0] = np.clip(Q[..., 0], 0, 100)
        gram_check[fold] = {"gram": F.evaluate(ST[fold], COEF["all_w0.35"])[0], "direct": score(Q, Yv, tv)[0]}
        assert abs(gram_check[fold]["gram"] - gram_check[fold]["direct"]) < 2e-6, gram_check[fold]
        del Ps, H0, B, Q
        print(fold, "stats done", f"{time.time() - t0:.0f}s rss {rss_mb():.0f} MB", flush=True)

    nd = {f: ST[f]["n"].sum(1) for f in FOLDS}
    EV = {f: {k: F.evaluate(ST[f], COEF[k]) for k in COMBOS} for f in FOLDS}
    rows = []
    for k in COMBOS:
        o = {"name": k, "w_" + "_".join(NAMES): [round(x, 6) for x in COMBOS[k]], "alpha00_RH_T_U_V": A13.round(4).tolist()}
        for f in FOLDS:
            s, r, sse, _ = EV[f][k]
            sr, rr, sser, _ = EV[f][REF]
            p = {"score": s, "r_RH_T_U_V": r.round(5).tolist(), "gain": s - sr,
                 "gain_per_var_RH_T_U_V": (-(r - rr) / 4).round(6).tolist(),
                 "gain_00UTC_only": F.evaluate(ST[f], hybrid(COEF[k], COEF[REF]))[0] - sr,
                 "gain_other_hours_only": F.evaluate(ST[f], hybrid(COEF[REF], COEF[k]))[0] - sr}
            if k != REF:
                p["boot"] = F.paired_day_bootstrap(sse, sser, nd[f], k=10, draws=10000, seed=0)
                p["blocks"] = [(b0, b1, round(x - y, 5)) for (b0, b1, x), (_, _, y)
                               in zip(blocks(sse, nd[f], ST[f]["days"]), blocks(sser, nd[f], ST[f]["days"]))]
            o[f] = p
        if k != REF:
            o["pass"] = bool(all(o[f]["gain"] >= BAR and o[f]["boot"]["p5"] > BAR_P5 for f in FOLDS))
        rows.append(o)
    t29 = {o["name"]: o for o in json.load(open(f"{OUTD}/t29/t29_eval.json"))["rows"]}
    R = {o["name"]: o for o in rows}
    checks = {"C15c_analog_vs_t29": {f: R[REF][f]["score"] - t29["C15c"][f]["score"] for f in FOLDS},
              "gram_vs_direct_all_w0.35": gram_check}
    checks["ok"] = all(abs(v) < 2e-6 for v in checks["C15c_analog_vs_t29"].values())
    assert checks["ok"], checks
    res = {"names": NAMES, "bar": {"gain": BAR, "p5": BAR_P5}, "checks": checks, "alone": alone, "rows": rows,
           "passing": [o["name"] for o in rows if o.get("pass")], "minutes": (time.time() - t0) / 60,
           "max_rss_mb": rss_mb()}
    os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
    json.dump(res, open(a.json, "w"), indent=1, default=float)
    np.savez(COEF_NPZ, **{f"{k}|C13halpha": COEF[k] for k in COMBOS})

    print("checks:", json.dumps(checks, default=float))
    print("alone:", {f: {n: round(v, 5) for n, v in alone[f].items()} for f in FOLDS})
    for o in rows:
        print(f"{o['name']:12s} " + " | ".join(
            f"{f} {o[f]['score']:.5f} gain {o[f]['gain']:+.5f} (00 {o[f]['gain_00UTC_only']:+.5f} oth "
            f"{o[f]['gain_other_hours_only']:+.5f}) var {o[f]['gain_per_var_RH_T_U_V']}" for f in FOLDS)
              + f" | pass {o.get('pass')}")
    for o in rows[1:]:
        print(f"  boot {o['name']:12s} " + " | ".join(
            f"{f} mean {b['mean']:+.5f} p5 {b['p5']:+.5f} P>0 {b['P(diff>0)']:.3f}" for f in FOLDS
            for b in [o[f]["boot"]]) + "  blocks " + " | ".join(
            f"{f} " + " ".join(f"{x[2]:+.4f}" for x in o[f]["blocks"]) for f in FOLDS))
    print("passing:", res["passing"])
    print(f"done {res['minutes']:.1f} min, max RSS {res['max_rss_mb']:.0f} MB")
