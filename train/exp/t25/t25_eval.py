"""T25 steps 2-3: the 00 UTC cold-start model (h00.py) inside the C11b blend, cross-fitted on V1 (June) / VM (May).

Blend members per fold: ens = t8_eval.BASE U-Net mean, FBn3 = joint per-pixel ridge (fam_eval.member).  00 UTC model
fitted on the 00 UTC frames of the fold's training days only.  All scores come from fitter.py (exact Gram algebra,
weights fitted on the other fold).  Rows:

  REF            C11b analog, T21 protocol: shared ridge weight fitted on the other fold with the old 00 UTC wind
                 fix (t8_eval.wind_map, alpha U/V 0.5) inside the objective.  Expected V1 0.47700 / VM 0.42776.
  S2             the same ridge weight as REF on each fold; the 00 UTC model replaces the wind fix, alpha_v fitted on
                 the other fold (step 2; bar >= +0.0015 vs REF on both folds).  S2_phys*: RH vapour-pressure inputs.
  C13h_analog    ridge weight fixed at 0.20 (the C13h build), alpha_v cross-fitted.
  S3_shared      shared ridge weight + alpha_v jointly cross-fitted (step 3)
  S3_per_var     per-variable weights + alpha_v
  S3_per_hour_var per (scored hour x variable) weights shrunk toward S3_shared (s chosen by a nested day split),
                 plus s = 0 and the old-fix variants (diagnostics, former T22c)
Also: score vs fixed ridge weight 0..0.5 (with the model / with the old fix), 00 UTC r per predictor, and a paired
day-block bootstrap (10 of the fold's days without replacement, 10^4 draws) of each row minus REF and minus
C13h_analog.

  python train/exp/t25/t25_eval.py --json train/exp/out/t25/t25_eval.json [--save-val train/exp/out/t25]
"""
import argparse, json, os, resource, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", ".."), os.path.join(HERE, "..", "fam2")]
import numpy as np
from common import load, splits, gfs_to_wrf, hours, score, C as CNORM
from t8_eval import BASE, wind_map, apply_fix, mean_of
from fam_eval import member
import fitter as F
import h00 as H

BAR = 0.0015
REF_EXPECTED = {"V1": 0.47700, "VM": 0.42776}
VARIANTS = {"h00": dict(lam=0.01, rh_phys=False), "h00_phys": dict(lam=0.01, rh_phys=True),
            "h00_phys_lam0.03": dict(lam=0.03, rh_phys=True)}
FOLDS = ("V1", "VM")


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--save-val", help="directory for the fold 00 UTC model predictions (H00_<fold>_val.npy)")
    a = ap.parse_args()
    COEF_NPZ = a.json.replace(".json", "_coef.npz")
    assert not os.path.exists(a.json) and not os.path.exists(COEF_NPZ), f"{a.json} exists"
    t0 = time.time()
    d = load()
    t, Y = d["ttr"], d["Ytr"]
    Xg = gfs_to_wrf(d["Xtr"], d)
    h = hours(t)
    ST = {k: {} for k in ["fix", *VARIANTS]}
    diag00 = {}
    for fold in FOLDS:
        tr, va = splits(t)[fold]
        tv, Yv = t[va], Y[va]
        m0 = hours(tv) == 0
        ens = mean_of(BASE[fold])
        fb = member("FBn3", fold)[0]
        lin = ens.copy()
        lin[..., 2:4] = wind_map(Xg, t, Y, tr, (0,))(Xg[va], tv)                      # RH/T unused (alpha 0)
        ST["fix"][fold] = F.fold_stats([ens, fb], Yv, tv, lin)
        iva = np.flatnonzero(va)[m0]
        r00 = lambda P: (np.sqrt(((P.astype(np.float64) - Yv[m0]) ** 2).mean((0, 1, 2))) / CNORM).round(4).tolist()
        diag00[fold] = {"n_fit_00": int((tr & (h == 0)).sum()), "n_val_00": int(m0.sum()),
                        "ens": r00(ens[m0]), "FBn3": r00(fb[m0]), "blend0.2": r00(0.8 * ens[m0] + 0.2 * fb[m0]),
                        "C11b_analog_w0.2_fix": r00(apply_fix(0.8 * ens + 0.2 * fb, tv, lin[..., 2:4], 0.5)[m0]),
                        "gfs_interp": r00(Xg[iva])}
        for k, kw in VARIANTS.items():
            mdl = H.fit_h00(d, Xg, tr & (h == 0), **kw)
            P = np.full_like(ens, np.nan)
            P[m0] = H.predict_h00(mdl, d["Xtr"][iva], Xg[iva])
            ST[k][fold] = F.fold_stats([ens, fb], Yv, tv, P)
            diag00[fold][k] = r00(P[m0])
            if a.save_val and k == "h00":
                os.makedirs(a.save_val, exist_ok=True)
                p = os.path.join(a.save_val, f"H00_{fold}_val.npy")
                assert not os.path.exists(p), p
                np.save(p, P)
            del mdl, P
        # materialized check of the Gram algebra on the C11b analog at w = 0.20
        G, N = F.pool([ST["fix"][fold]])
        Cf, _ = F.fit_coef(G, N, 2, True, "shared", alpha=(0, 0, .5, .5), w_fixed=[0.8, 0.2])
        direct = score(apply_fix(0.8 * ens + 0.2 * fb, tv, lin[..., 2:4], 0.5), Yv, tv)[0]
        diag00[fold]["gram_check_w0.2"] = {"gram": F.evaluate(ST["fix"][fold], Cf)[0], "direct": direct}
        assert abs(diag00[fold]["gram_check_w0.2"]["gram"] - direct) < 2e-6, diag00[fold]["gram_check_w0.2"]
        del ens, fb, lin
        print(fold, "stats done", f"{time.time() - t0:.0f}s rss {rss_mb():.0f} MB", flush=True)
    del Xg

    OLD = (0, 0, .5, .5)
    R = {}                                                   # name -> (stats key, {fold: fitter fold result})

    def fixed_w(sk, wf, alpha="fit"):
        """Shared member weights fixed per fold (dict) or globally; alpha cross-fitted (or fixed)."""
        return {f: F.fit_blend(ST[sk], "shared", alpha=alpha,
                               w_fixed=wf[f] if isinstance(wf, dict) else wf)["folds"][f] for f in FOLDS}

    R["REF_C11b_analog"] = ("fix", F.fit_blend(ST["fix"], "shared", alpha=OLD)["folds"])
    w_ref = {f: R["REF_C11b_analog"][1][f]["coef"][1, 0, :2] for f in FOLDS}
    for k in VARIANTS:
        R["S2" + k[3:]] = (k, fixed_w(k, w_ref))
    R["C13h_analog"] = ("h00", fixed_w("h00", [0.8, 0.2]))
    R["diag_fix_w0.20"] = ("fix", fixed_w("fix", [0.8, 0.2], OLD))
    fits = {"S3_shared": ("h00", "shared", {}), "S3_per_var": ("h00", "per_var", {}),
            "S3_per_hour_var": ("h00", "per_hour_var", {}),
            "S3_per_hour_var_s0": ("h00", "per_hour_var", {"shrink": 0.0}),
            "S3_phys_shared": ("h00_phys", "shared", {}), "S3_phys_per_var": ("h00_phys", "per_var", {}),
            "S3_phys_per_hour_var": ("h00_phys", "per_hour_var", {}),
            "diag_fix_per_var": ("fix", "per_var", {"alpha": OLD}),
            "diag_fix_per_hour_var": ("fix", "per_hour_var", {"alpha": OLD})}
    FULL, COEF = {}, {}
    r = F.fit_blend(ST["h00"], "shared", w_fixed=[0.8, 0.2])                       # alphas for the C13h build
    COEF.update({"C13h|fitV1": r["fit"]["V1"], "C13h|fitVM": r["fit"]["VM"], "C13h|pooled": r["fit_pooled"]})
    FULL["C13h"] = {"fit_V1": F.describe(r["fit"]["V1"], 2), "fit_VM": F.describe(r["fit"]["VM"], 2),
                    "fit_pooled": F.describe(r["fit_pooled"], 2)}
    for nm, (sk, sch, kw) in fits.items():
        r = F.fit_blend(ST[sk], sch, **kw)
        R[nm] = (sk, r["folds"])
        FULL[nm] = {"fit_V1": F.describe(r["fit"]["V1"], 2), "fit_VM": F.describe(r["fit"]["VM"], 2),
                    "fit_pooled": F.describe(r["fit_pooled"], 2)}
        COEF.update({f"{nm}|fitV1": r["fit"]["V1"], f"{nm}|fitVM": r["fit"]["VM"], f"{nm}|pooled": r["fit_pooled"]})
    print("fits done", f"{time.time() - t0:.0f}s", flush=True)

    sse = {nm: {f: F.evaluate(ST[sk][f], rr[f]["coef"])[2] for f in FOLDS} for nm, (sk, rr) in R.items()}
    nd = {f: ST["fix"][f]["n"].sum(1) for f in FOLDS}
    for k in ST:
        for f in FOLDS:
            assert ST[k][f]["days"] == ST["fix"][f]["days"]
    out_rows = []
    for nm, (sk, rr) in R.items():
        o = {"name": nm, "stats": sk}
        for f in FOLDS:
            o[f] = {"score": rr[f]["score"], "r_RH_T_U_V": np.round(rr[f]["r"], 5).tolist(),
                    **F.describe(rr[f]["coef"], 2), **rr[f].get("info", {})}
        for base in ("REF_C11b_analog", "C13h_analog"):
            g = {f: rr[f]["score"] - R[base][1][f]["score"] for f in FOLDS}
            o[f"gain_vs_{base}"] = g
            o[f"pass_vs_{base}"] = bool(min(g.values()) >= BAR)
            if nm != base:
                o[f"boot_vs_{base}"] = {f: F.paired_day_bootstrap(sse[nm][f], sse[base][f], nd[f], k=10, draws=10000,
                                                                  seed=0) for f in FOLDS}
        out_rows.append(o)
    # ridge-weight curves (E6 / E1): fixed shared weight, alpha cross-fitted (h00) or the old fix
    curve = {}
    for w in np.round(np.arange(0, 0.501, 0.05), 2):
        m_ = fixed_w("h00", [1 - w, w])
        o_ = fixed_w("fix", [1 - w, w], OLD)
        curve[f"{w:.2f}"] = {f: {"h00": m_[f]["score"], "old_fix": o_[f]["score"]} for f in FOLDS}
    ref_ok = {f: abs(R["REF_C11b_analog"][1][f]["score"] - REF_EXPECTED[f]) < 5e-6 for f in FOLDS}
    res = {"ref_expected": REF_EXPECTED, "ref_reproduced": ref_ok, "bar": BAR, "diag00_r": diag00,
           "rows": out_rows, "fit_for_build": FULL, "w_curve": curve,
           "minutes": (time.time() - t0) / 60, "max_rss_mb": rss_mb()}
    os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
    json.dump(res, open(a.json, "w"), indent=1, default=float)
    np.savez(COEF_NPZ, **COEF)

    print("REF reproduced:", ref_ok, {f: round(R["REF_C11b_analog"][1][f]["score"], 5) for f in FOLDS})
    print("00 UTC r = RMSE/C (RH T U V):")
    for f in FOLDS:
        for k, v in diag00[f].items():
            if isinstance(v, list):
                print(f"  {f} {k:22s} {v}")
    for o in out_rows:
        print(f"{o['name']:22s} " + " | ".join(
            f"{f} {o[f]['score']:.5f} ({o['gain_vs_REF_C11b_analog'][f]:+.5f} REF, {o['gain_vs_C13h_analog'][f]:+.5f} C13h)"
            f" r {o[f]['r_RH_T_U_V']} a00 {o[f]['alpha00_RH_T_U_V']} w {o[f]['blend_w_hour_var_member'][1][0][1]:.2f}"
            + (f" s {o[f]['shrink']}" if "shrink" in o[f] else "") for f in FOLDS)
              + f" | pass REF {o['pass_vs_REF_C11b_analog']} C13h {o['pass_vs_C13h_analog']}")
    print("bootstrap (10 days, 1e4 draws) vs REF / vs C13h analog: mean sd p5 p95 P>0")
    for o in out_rows:
        for base in ("REF_C11b_analog", "C13h_analog"):
            b = o.get(f"boot_vs_{base}")
            if b:
                print(f"  {o['name']:22s} vs {base[:4]} " + " | ".join(
                    f"{f} {b[f]['mean']:+.5f} {b[f]['sd']:.5f} [{b[f]['p5']:+.5f},{b[f]['p95']:+.5f}] {b[f]['P(diff>0)']:.3f}"
                    for f in FOLDS))
    print("w curve (h00 / old fix):")
    for w, c in curve.items():
        print(f"  w {w}: " + " | ".join(f"{f} {c[f]['h00']:.5f} / {c[f]['old_fix']:.5f}" for f in FOLDS))
    print(f"done {res['minutes']:.1f} min, max RSS {res['max_rss_mb']:.0f} MB")
