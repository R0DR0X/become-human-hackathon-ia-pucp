"""T22d: pre-registered fixed-weight combinations of the validated members with the T25 00 UTC model, judged on
V1 (June) and VM (May) against the C13h analog and the C11b analog.

Members per fold (validation predictions, RH clipped per member):
  ens   = t8_eval.BASE[fold] U-Net mean (ens20 analog)      FBn3  = fam_eval.member("FBn3", fold)
  AnEnR = out/t22a/AnEnR_{v1,vmfwd}_val.npy (VM: forward-chain analog pool, as the test)
  LGBr  = out/t22b/LGBr_{v1,vm}_val.npy                     h00   = out/t25/H00_{V1,VM}_val.npy (00 UTC model)
Scores are exact from fitter.fold_stats Gram matrices on [ens, FBn3, AnEnR, LGBr, h00].

  final(h != 00) = w . P          final(00 UTC) = alpha_v * h00 + (1 - alpha_v) * w . P
Pre-registered member weights w (NOT tuned on the folds):
  C13h_analog [0.80, 0.20, 0,    0   ]   (reference)
  C14a        [0.70, 0.20, 0,    0.10]
  C14b        [0.70, 0,    0.20, 0.10]
  C14c        [0.65, 0.15, 0.10, 0.10]
  diag_AnEnR  [0.80, 0,    0.20, 0   ]   (diagnostic only: C13a analog with the 00 UTC model)
alpha protocols:  "xfit"  alpha_v fitted on the other fold for the given w (as t25_eval's C13h_analog)  [primary]
                  "fixed" alpha_v = the C13h build alphas (t25_eval_v2_coef.npz 'C13h|fitV1') on both folds
REF_C11b_analog: [ens, FBn3], shared weight cross-fitted with the old 0.5 wind fix (T21; V1 0.47700 / VM 0.42776).
Per combination: scores and r = RMSE/C per variable, gain vs C13h analog and vs REF, paired day bootstrap vs the
C13h analog (10 days without replacement, 1e4 draws), 00 UTC vs other-hours split of the gain vs C13h (hybrid
coefficients: the combination's 00 UTC row with the C13h rows elsewhere, and vice versa).
Checks: REF and C13h analog reproduce t25_eval_v2; old-fix analogs of C13a / C13b reproduce T22a / T22b; Gram vs a
materialized prediction for C14c on each fold.

  python train/exp/t22d/t22d_eval.py --json train/exp/out/t22d/t22d_eval.json
"""
import argparse, json, os, resource, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "fam2"),
                os.path.join(HERE, "..", "t25")]
import numpy as np
from common import load, splits, gfs_to_wrf, hours, score
from t8_eval import BASE, wind_map, apply_fix, mean_of
from fam_eval import member
import fitter as F

OUTD = os.path.join(HERE, "..", "out")
FOLDS = ("V1", "VM")
NAMES = ["ens", "FBn3", "AnEnR", "LGBr"]
COMBOS = {"C13h_analog": [0.80, 0.20, 0.0, 0.0], "C14a": [0.70, 0.20, 0.0, 0.10], "C14b": [0.70, 0.0, 0.20, 0.10],
          "C14c": [0.65, 0.15, 0.10, 0.10], "diag_AnEnR": [0.80, 0.0, 0.20, 0.0]}
CANDS = ("C14a", "C14b", "C14c")
OLD = (0, 0, .5, .5)
BAR = 0.0015
EXPECT = {"REF": {"V1": 0.47700, "VM": 0.42776}, "C13h_analog": {"V1": 0.48311, "VM": 0.42918},
          "C13a_oldfix": {"V1": 0.48296, "VM": 0.42981}, "C13b_oldfix_gain_vs_REF": {"V1": 0.0050, "VM": 0.0031}}


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def clipped(p):
    P = np.load(p).astype(np.float32)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def sub(st, idx):
    """Fold stats restricted to member indices idx (+ the model slot, if any)."""
    K = st["G"].shape[-1]
    ix = list(idx) + ([K - 1] if st["model"] else [])
    return {**st, "G": st["G"][..., ix, :][..., ix], "M": len(idx)}


def hybrid(C_a, C_b):
    """00 UTC row of C_a, other hours of C_b."""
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
    d = load()
    t, Y = d["ttr"], d["Ytr"]
    Xg = gfs_to_wrf(d["Xtr"], d)
    ST, STF, gram_check = {}, {}, {}
    for fold in FOLDS:
        tr, va = splits(t)[fold]
        tv, Yv = t[va], Y[va]
        tag = fold.lower()
        Ps = [mean_of(BASE[fold]), member("FBn3", fold)[0],
              clipped(f"{OUTD}/t22a/AnEnR_{'v1' if fold == 'V1' else 'vmfwd'}_val.npy"),
              clipped(f"{OUTD}/t22b/LGBr_{tag}_val.npy")]
        H0 = np.load(f"{OUTD}/t25/H00_{fold}_val.npy").astype(np.float32)
        for P in Ps + [H0]:
            assert P.shape == Yv.shape, (fold, P.shape, Yv.shape)
        m0 = hours(tv) == 0
        assert np.isfinite(H0[m0]).all() and all(np.isfinite(P).all() for P in Ps)
        ST[fold] = F.fold_stats(Ps, Yv, tv, h00=H0)
        lin = Ps[0].copy()
        lin[..., 2:4] = wind_map(Xg, t, Y, tr, (0,))(Xg[va], tv)                    # RH/T unused (alpha 0)
        STF[fold] = F.fold_stats(Ps, Yv, tv, h00=lin)
        # materialized check of C14c with the fixed C13h alphas
        w = np.array(COMBOS["C14c"], np.float32)
        B = sum(w[i] * Ps[i] for i in range(4))
        Q = B.copy()
        Q[m0] = A13.astype(np.float32) * H0[m0] + (1 - A13).astype(np.float32) * B[m0]
        G_, N_ = F.pool([ST[fold]])
        Cf, _ = F.fit_coef(G_, N_, 4, True, "shared", alpha=tuple(A13), w_fixed=COMBOS["C14c"])
        gram_check[fold] = {"gram": F.evaluate(ST[fold], Cf)[0], "direct": score(Q, Yv, tv)[0]}
        assert abs(gram_check[fold]["gram"] - gram_check[fold]["direct"]) < 2e-6, gram_check[fold]
        del Ps, H0, lin, B, Q
        print(fold, "stats done", f"{time.time() - t0:.0f}s rss {rss_mb():.0f} MB", flush=True)
    del Xg
    assert ST["V1"]["days"] == STF["V1"]["days"] and ST["VM"]["days"] == STF["VM"]["days"]

    # references
    ref = F.fit_blend({f: sub(STF[f], [0, 1]) for f in FOLDS}, "shared", alpha=OLD)
    REF = {f: ref["folds"][f] for f in FOLDS}
    oldfix = {k: F.fit_blend(STF, "shared", alpha=OLD, w_fixed=COMBOS[k])["folds"] for k in COMBOS}
    oldfix["C13b"] = oldfix["C14a"]

    R, COEF = {}, {}
    for k, w in COMBOS.items():
        rx = F.fit_blend(ST, "shared", alpha="fit", w_fixed=w)
        rf = F.fit_blend(ST, "shared", alpha=tuple(A13), w_fixed=w)
        R[k] = {"xfit": rx["folds"], "fixed": rf["folds"]}
        COEF[f"{k}|fitV1"] = rx["fit"]["V1"]
        COEF[f"{k}|C13halpha"] = rf["fit"]["V1"]
        COEF[f"{k}|pooled"] = rx["fit_pooled"]
    nd = {f: ST[f]["n"].sum(1) for f in FOLDS}

    rows = []
    for k in COMBOS:
        o = {"name": k, "w_ens_FBn3_AnEnR_LGBr": COMBOS[k], "build_alpha_fitV1": COEF[f"{k}|fitV1"][0, :, 4].round(4).tolist()}
        for prot in ("xfit", "fixed"):
            rr, rh = R[k][prot], R["C13h_analog"][prot]
            p = {}
            for f in FOLDS:
                C, Ch = rr[f]["coef"], rh[f]["coef"]
                s, r, sse, _ = F.evaluate(ST[f], C)
                sh, rhh, sseh, _ = F.evaluate(ST[f], Ch)
                s00 = F.evaluate(ST[f], hybrid(C, Ch))[0] - sh
                soth = F.evaluate(ST[f], hybrid(Ch, C))[0] - sh
                p[f] = {"score": s, "r_RH_T_U_V": r.round(5).tolist(), "alpha00": C[0, :, 4].round(3).tolist(),
                        "gain_vs_C13h": s - sh, "dr_vs_C13h": (r - rhh).round(5).tolist(),
                        "gain_vs_REF": s - REF[f]["score"], "dr_vs_REF": (r - REF[f]["r"]).round(5).tolist(),
                        "gain_vs_C13h_00UTC_only": s00, "gain_vs_C13h_other_hours_only": soth,
                        "boot_vs_C13h": F.paired_day_bootstrap(sse, sseh, nd[f], k=10, draws=10000, seed=0)
                        if k != "C13h_analog" else None}
            p["pos_vs_C13h_both"] = bool(min(p[f]["gain_vs_C13h"] for f in FOLDS) > 0)
            p["bar_vs_C13h_both"] = bool(min(p[f]["gain_vs_C13h"] for f in FOLDS) >= BAR)
            o[prot] = p
        o["oldfix"] = {f: {"score": oldfix[k][f]["score"], "gain_vs_REF": oldfix[k][f]["score"] - REF[f]["score"]}
                       for f in FOLDS}
        rows.append(o)

    checks = {"REF": {f: round(REF[f]["score"], 5) for f in FOLDS},
              "C13h_analog_xfit": {f: round(R["C13h_analog"]["xfit"][f]["score"], 5) for f in FOLDS},
              "C13a_oldfix(diag_AnEnR)": {f: round(oldfix["diag_AnEnR"][f]["score"], 5) for f in FOLDS},
              "C13b_oldfix_gain_vs_REF": {f: round(oldfix["C13b"][f]["score"] - REF[f]["score"], 5) for f in FOLDS},
              "gram_vs_direct_C14c_fixedalpha": gram_check, "C13h_build_alpha": A13.round(4).tolist()}
    ok = {"REF": all(abs(checks["REF"][f] - EXPECT["REF"][f]) < 5e-6 for f in FOLDS),
          "C13h_analog": all(abs(checks["C13h_analog_xfit"][f] - EXPECT["C13h_analog"][f]) < 5e-6 for f in FOLDS),
          "C13a_oldfix": all(abs(checks["C13a_oldfix(diag_AnEnR)"][f] - EXPECT["C13a_oldfix"][f]) < 5e-6 for f in FOLDS),
          "C13b_oldfix": all(abs(checks["C13b_oldfix_gain_vs_REF"][f] - EXPECT["C13b_oldfix_gain_vs_REF"][f]) < 6e-5
                             for f in FOLDS)}
    checks["ok"] = ok
    res = {"expect": EXPECT, "checks": checks, "bar": BAR, "rows": rows, "minutes": (time.time() - t0) / 60,
           "max_rss_mb": rss_mb()}
    os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
    json.dump(res, open(a.json, "w"), indent=1, default=float)
    np.savez(COEF_NPZ, **COEF)

    print("checks:", json.dumps(checks, default=float))
    for prot in ("xfit", "fixed"):
        print(f"\n== alpha {prot} ==")
        for o in rows:
            p = o[prot]
            print(f"{o['name']:12s} " + " | ".join(
                f"{f} {p[f]['score']:.5f} C13h {p[f]['gain_vs_C13h']:+.5f} (00 {p[f]['gain_vs_C13h_00UTC_only']:+.5f}"
                f" oth {p[f]['gain_vs_C13h_other_hours_only']:+.5f}) REF {p[f]['gain_vs_REF']:+.5f} dr {p[f]['dr_vs_C13h']}"
                for f in FOLDS) + f" | pos {p['pos_vs_C13h_both']} bar {p['bar_vs_C13h_both']}")
        for o in rows:
            p = o[prot]
            if p["V1"]["boot_vs_C13h"]:
                print(f"  boot {o['name']:12s} " + " | ".join(
                    f"{f} mean {b['mean']:+.5f} sd {b['sd']:.5f} p5 {b['p5']:+.5f} p95 {b['p95']:+.5f} P>0 {b['P(diff>0)']:.3f}"
                    for f in FOLDS for b in [p[f]["boot_vs_C13h"]]))
    print("\nold fix (no 00 UTC model) gain vs REF:", {o["name"]: {f: round(o["oldfix"][f]["gain_vs_REF"], 5)
                                                               for f in FOLDS} for o in rows})
    print("build alphas (fit V1):", {o["name"]: o["build_alpha_fitV1"] for o in rows})
    print(f"done {res['minutes']:.1f} min, max RSS {res['max_rss_mb']:.0f} MB")
