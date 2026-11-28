"""T31: does a U-Net that corrects the out-of-fold zoo8 (unet.py --base-npz, "Z") beat the default U-Net ("B") once
both are blended as C15a?  V1 (June) and VM (May), official metric, T25 fitter, nothing fitted on the folds.

Members per fold (validation predictions, RH clipped per member):
  Z    = 2-seed mean of out/t31/T31Z_<fold>_s{0,1}_val.npy      (base = out-of-fold 24-hour zoo8, train/exp/t31/zoo_oof.py)
  B    = 2-seed mean of out/t31/T31B_<fold>_s{0,1}_val.npy      (default unet.py, same session and config: matched baseline)
  zoo8 = out/t29/zoo8_{V1,VM}.npy (T29's fold zoo; equals the held-out rows of the Z base at the scored hours)
  ens  = t8_eval.BASE[fold] U-Net mean (ens20 analog; diagnostics only)
  h00  = out/t25/H00_{V1,VM}_val.npy (00 UTC model), alphas = the C13h build alphas (as t29_eval.py)
  final(h != 00) = w . P          final(00 UTC) = alpha_v * h00 + (1 - alpha_v) * w . P
Pre-registered weights on [Z, B, zoo8, ens]:
  B_C15a [0, .60, .40, 0]  (reference: the blended baseline)    Z_C15a [.60, 0, .40, 0]  (primary)
  Z_alone [1, 0, 0, 0]     B_alone [0, 1, 0, 0]                  (each + the 00 UTC model)
  diagnostics: Z_080 [.80, 0, .20, 0];  ensZ [.20, 0, .40, .40] vs ensB [0, .20, .40, .40] (a 2-seed member added to
  the C15a analog C15a_ens [0, 0, .40, .60])
Pass (T31 bar): Z_C15a - B_C15a >= +0.003 on BOTH folds.  Also reported: Z_alone - B_C15a (secondary), paired day
bootstrap (10 days, 1e4 draws, seed 0), 5-day blocks, 00 UTC / other-hours split, per-variable RMSE / C.

  python train/exp/t31/t31_eval.py --json train/exp/out/t31/t31_eval.json
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "t25"),
                os.path.join(HERE, "..", "t29"), os.path.join(HERE, "..", "fam2")]
import numpy as np
from common import load, splits, hours, score
from t8_eval import BASE, mean_of
from t29_eval import clipped, hybrid, blocks
import fitter as F

OUTD = os.path.normpath(os.path.join(HERE, "..", "out"))
FOLDS = ("V1", "VM")
NAMES = ["Z", "B", "zoo8", "ens"]
COMBOS = {"B_C15a": [0, .60, .40, 0], "Z_C15a": [.60, 0, .40, 0], "Z_alone": [1, 0, 0, 0], "B_alone": [0, 1, 0, 0],
          "Z_080": [.80, 0, .20, 0], "C15a_ens": [0, 0, .40, .60], "ensZ": [.20, 0, .40, .40], "ensB": [0, .20, .40, .40]}
PAIRS = {"Z_C15a - B_C15a (bar)": ("Z_C15a", "B_C15a"), "Z_alone - B_C15a": ("Z_alone", "B_C15a"),
         "Z_alone - B_alone": ("Z_alone", "B_alone"), "Z_080 - B_C15a": ("Z_080", "B_C15a"),
         "ensZ - ensB": ("ensZ", "ensB"), "ensZ - C15a_ens": ("ensZ", "C15a_ens")}
BAR = 0.003


def seeds(prefix, fold):
    fs = [f"{OUTD}/{prefix}_{fold.lower()}_s{k}" for k in (0, 1)]
    js = [json.load(open(f + ".json")) for f in fs]
    P = sum(np.load(f + "_val.npy").astype(np.float32) for f in fs) / 2
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P, [j["val_score"] for j in js], [j["minutes"] for j in js]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--z", default="t31/T31Z", help="run prefix under train/exp/out (test of the script: t23/T23R)")
    ap.add_argument("--b", default="t31/T31B")
    a = ap.parse_args()
    assert not os.path.exists(a.json), f"{a.json} exists"
    t0 = time.time()
    A13 = np.load(f"{OUTD}/t25/t25_eval_v2_coef.npz")["C13h|fitV1"][0, :, 2]
    COEF = {}
    for k, w in COMBOS.items():
        Gz = np.zeros((8, 4, len(NAMES) + 1, len(NAMES) + 1))
        Cf, _ = F.fit_coef(Gz, 1.0, len(NAMES), True, "shared", alpha=tuple(A13), w_fixed=w)
        assert np.allclose(Cf.sum(-1), 1) and np.allclose(Cf[1:, :, :-1], w) and np.allclose(Cf[0, :, -1], A13)
        COEF[k] = Cf
    d = load()
    t, Y = d["ttr"], d["Ytr"]
    ST, alone, seed_info, check = {}, {}, {}, {}
    for fold in FOLDS:
        _, va = splits(t)[fold]
        tv, Yv = t[va], Y[va]
        Zp, zs, zm = seeds(a.z, fold)
        Bp, bs, bm = seeds(a.b, fold)
        seed_info[fold] = {"Z_seed_val_plain": zs, "B_seed_val_plain": bs, "Z_minutes": zm, "B_minutes": bm}
        Ps = [Zp, Bp, clipped(f"{OUTD}/t29/zoo8_{fold}.npy"), mean_of(BASE[fold])]
        H0 = np.load(f"{OUTD}/t25/H00_{fold}_val.npy").astype(np.float32)
        ms, m0 = hours(tv) % 3 == 0, hours(tv) == 0
        assert all(P.shape == Yv.shape for P in Ps + [H0])
        assert np.isfinite(H0[m0]).all() and all(np.isfinite(P[ms]).all() for P in Ps)
        ST[fold] = F.fold_stats(Ps, Yv, tv, h00=H0)
        alone[fold] = {n: {"score": float(s), "rmse": {k: float(x) for k, x in r.items()}}
                       for n, P in zip(NAMES, Ps) for s, r in [score(P, Yv, tv)]}
        w = np.array(COMBOS["Z_C15a"], np.float32)                     # materialized check of the primary blend
        Bl = sum(w[i] * Ps[i] for i in range(len(Ps)) if w[i] > 0)
        Q = Bl.copy()
        Q[m0] = A13.astype(np.float32) * H0[m0] + (1 - A13).astype(np.float32) * Bl[m0]
        check[fold] = {"gram": F.evaluate(ST[fold], COEF["Z_C15a"])[0], "direct": score(Q, Yv, tv)[0]}
        assert abs(check[fold]["gram"] - check[fold]["direct"]) < 2e-6, check[fold]
        del Ps, H0, Bl, Q
        print(fold, "stats done", f"{time.time() - t0:.0f}s", flush=True)
    nd = {f: ST[f]["n"].sum(1) for f in FOLDS}
    EV = {f: {k: F.evaluate(ST[f], COEF[k]) for k in COMBOS} for f in FOLDS}
    rows = {k: {f: {"score": EV[f][k][0], "r_RH_T_U_V": EV[f][k][1].round(5).tolist(),
                    "rmse_RH_T_U_V": (EV[f][k][1] * F.CNORM).round(4).tolist()} for f in FOLDS} for k in COMBOS}
    gains = {}
    for name, (x, y) in PAIRS.items():
        gains[name] = {}
        for f in FOLDS:
            sx, rx, ssx, _ = EV[f][x]
            sy, ry, ssy, _ = EV[f][y]
            Cy, Cx = COEF[y], COEF[x]
            gains[name][f] = {"gain": sx - sy, "d_rmse_RH_T_U_V": ((rx - ry) * F.CNORM).round(4).tolist(),
                              "boot": F.paired_day_bootstrap(ssx, ssy, nd[f], k=10, draws=10000, seed=0),
                              "blocks": [(b0, b1, round(p - q, 5)) for (b0, b1, p), (_, _, q)
                                         in zip(blocks(ssx, nd[f], ST[f]["days"]), blocks(ssy, nd[f], ST[f]["days"]))],
                              "gain_00UTC_only": F.evaluate(ST[f], hybrid(Cx, Cy))[0] - sy,
                              "gain_other_hours_only": F.evaluate(ST[f], hybrid(Cy, Cx))[0] - sy}
    bar = gains["Z_C15a - B_C15a (bar)"]
    res = {"runs": {"Z": a.z, "B": a.b}, "names": NAMES, "combos": COMBOS, "alpha00_RH_T_U_V": A13.round(4).tolist(), "bar": BAR,
           "seeds": seed_info, "alone_plain_no_h00": alone, "rows": rows, "gains": gains, "gram_check": check,
           "pass": bool(all(bar[f]["gain"] >= BAR for f in FOLDS)),
           "pass_secondary_Z_alone": bool(all(gains["Z_alone - B_C15a"][f]["gain"] >= BAR for f in FOLDS)),
           "minutes": (time.time() - t0) / 60}
    json.dump(res, open(a.json, "w"), indent=1, default=float)
    print("seeds:", json.dumps(seed_info))
    for f in FOLDS:
        print(f"== {f} alone (plain): " + "  ".join(f"{n} {alone[f][n]['score']:.5f} {alone[f][n]['rmse']}" for n in NAMES))
    for k in COMBOS:
        print(f"{k:9s} " + " | ".join(f"{f} {rows[k][f]['score']:.5f} rmse {rows[k][f]['rmse_RH_T_U_V']}" for f in FOLDS))
    for name, g in gains.items():
        print(f"{name:24s} " + " | ".join(
            f"{f} {g[f]['gain']:+.5f} (p5 {g[f]['boot']['p5']:+.5f}, P>0 {g[f]['boot']['P(diff>0)']:.2f}; 00 "
            f"{g[f]['gain_00UTC_only']:+.5f} oth {g[f]['gain_other_hours_only']:+.5f}) dRMSE {g[f]['d_rmse_RH_T_U_V']}"
            for f in FOLDS))
        print(" " * 25 + "blocks " + " | ".join(f"{f} " + " ".join(f"{b[2]:+.4f}" for b in g[f]["blocks"]) for f in FOLDS))
    print("gram check:", check)
    print("PASS (Z_C15a - B_C15a >= +0.003 both folds):", res["pass"], "| secondary Z_alone:", res["pass_secondary_Z_alone"])
