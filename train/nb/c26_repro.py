"""C26 and C26m2 for TARGET C26 / C26m2 of train/submission_notebook.ipynb (T88): C20d plus the T83 00 UTC RH
rebuild, and C26 plus the public period-mean shift without its 00 UTC RH part.

  C26 = C20d (train/nb/c20d_repro.py on train/nb/c19_repro.py) with four changes, all at RH 00 UTC except (d):
    (a) the 00 UTC model for RH = h00.fit_h00(..., lam=0.01, rh_phys=True) on all training 00 UTC frames (T/U/V of its
        prediction equal the notebook's 00 UTC model, checked)
    (b) at 00 UTC, RH only, the zoo weight of the non-h00 blend is 0 and goes to the U-Net slot
    (c) alpha_RH = 0.7049391116252829 (fitted on the V1 u V2 00 UTC RH rows, T83); T, U, V keep the C17b alphas
    (d) the T58 rollout member AR is re-run from the rh_phys 00 UTC frame, with rh_phys also in its inner lambda
        choice (t83_lib.ar_member83); its blend weights stay RH/T 0.15, U 0, V 0.10
    then the U/V distance gate, as C19 / C20d.
  C26m2 = C26 + lam . D, rounded to 3 decimals, RH clipped to [0, 100] afterwards
    lam = RH -0.2534 at 03..21 UTC and 0 at 00 UTC, V +0.1102 at all scored hours, T and U 0: the vertex of the T63
          public-leaderboard probes (L110) without its 00 UTC RH part
    D   = the C20dm D (train/nb/c20dm_repro.period_mean_d: test-period mean of ZOOA1 - SLOT from the C19 members)

Code: a byte copy of train/exp/t83/t83_lib.py in train/nb/c26/ (sha256 checked against the "c26" entry of
models/manifest.json).  The functions below are the C26 / C26m2 blocks of train/exp/t83/t83_build.py main() and its
`rebuild` turned into functions (same steps, same order, same dtypes), on the notebook's full test rows instead of the
scored rows that t83_build.py reads from bh-t62-build (row-wise identical).  Nothing is tuned here.
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import c19_repro as C19R  # noqa: E402  (puts the t58_lib / t54_lib byte copies on sys.path first)
COPIES = os.path.join(HERE, "c26")
if COPIES not in sys.path:
    sys.path.insert(0, COPIES)
import t83_lib as T83  # noqa: E402  (byte copy of train/exp/t83/t83_lib.py)

T, A = C19R.T, C19R.A
GATE_VARS = C19R.GATE_VARS
VARS = ("RH", "T", "U", "V")


def h00_phys(ctx):
    """The rh_phys 00 UTC model of t83_build.py ('# ---- 2.'): h00.fit_h00 on all training 00 UTC frames, lam 0.01."""
    import h00 as H
    from common import gfs_to_wrf, hours
    d = ctx.d
    return H.fit_h00(d, gfs_to_wrf(d["Xtr"], d), hours(d["ttr"]) == 0, lam=0.01, rh_phys=True)


def rollout_phys(ctx, tte, ZOO5, mdlp):
    """AR re-run from the rh_phys 00 UTC frame (t83_lib.ar_member83 with mdlp and rh_phys=True), as t83_build.py; laid
    out like c19_repro.rollout_test: NaN outside the scored hours, RH clipped.  Returns (AR, info)."""
    import h00 as H
    from common import hours
    sc = hours(tte) % 3 == 0
    ta = time.time()
    assert (ctx.t[ctx.ntr:] == tte).all() and len(ctx.t) - ctx.ntr == len(tte)
    Xg = ctx.G[:ctx.ntr].reshape(ctx.ntr, 70, 35, 4)
    li = ctx.lag_rows(A.AR_LAGS)
    Bp, outp, info = T83.ar_member83(ctx, ctx.d, Xg, "full", mdlp, li, H, rh_phys=True)
    Pp, nfill = T.ar_fields(Bp, outp, tte[sc], ZOO5[sc])
    Pp[..., 0] = np.clip(Pp[..., 0], 0, 100)
    assert np.isfinite(Pp).all()
    AR = np.full_like(ZOO5, np.nan)
    AR[sc] = Pp
    del Xg, Bp, outp, Pp
    info["scored_rows_filled_with_zoo5"] = nfill
    info["seconds"] = round(time.time() - ta, 1)
    return AR, info


def h00_rh(R, H0, mdlp, d):
    """H0 (the notebook's 00 UTC model on the test 00 UTC frames) with RH from the rh_phys model; T/U/V of the rh_phys
    prediction must equal H0 (max |d| < 1e-3), as t83_build.py.  Returns (H0n, info)."""
    H0p = R.predict_h00(mdlp, d)
    info = {"phys_vs_H0_max_abs": np.abs(H0p - H0).max((0, 1, 2)).tolist(),
            "phys_minus_H0_RH_mean": float((H0p[..., 0] - H0[..., 0]).mean()),
            "phys_vs_H0_RH_mean_abs": float(np.abs(H0p[..., 0] - H0[..., 0]).mean())}
    assert max(info["phys_vs_H0_max_abs"][1:]) < 1e-3, info
    H0n = H0.copy()
    H0n[..., 0] = H0p[..., 0]                                                 # only RH changes
    return H0n, info


def coef_c26(Cr19, coef, alpha_rh):
    """(8, 4, 5) C26 coefficients on [SLOT, zoo, LGBr, AR, h00]: Cr19 with the 00 UTC RH row rebuilt (t83_build.py):
    zoo weight 0 (moved to SLOT), alpha_RH = alpha_rh."""
    Cr26 = Cr19.copy()
    a17 = coef[0, 0, 3]
    w = Cr19[0, 0, :4] / (1 - a17)                                             # [SLOT, zoo, LGBr, AR] at 00 UTC
    assert abs(w.sum() - 1) < 1e-9
    w[0] += w[1]
    w[1] = 0.0
    Cr26[0, 0, :4] = (1 - alpha_rh) * w
    Cr26[0, 0, 4] = alpha_rh
    assert np.allclose(Cr26[0].sum(1), 1) and np.array_equal(Cr26[1:], Cr19[1:]) and np.array_equal(Cr26[0, 1:], Cr19[0, 1:])
    return Cr26


def assemble_c26(R, SLOT, ZA, LGBR, AR, coef, w_R, alpha_rh, kappa, d0, H0, tte, dte, ted):
    """C26 = assemble_coef([SLOT, ZA, LGBR, AR], coef_c26(...), H0) + the U/V distance gate, as t83_build.rebuild
    (c19_repro.assemble_c19 with the C26 coefficients; the gate uses the C17b alphas).  Returns (P, info)."""
    from common import hours
    hte = hours(tte)
    sc = hte % 3 == 0
    coef = np.asarray(coef, np.float64)
    assert coef.shape == (8, 4, 4)
    alpha = coef[0, :, 3]                                                      # C17b alphas: the gate scaling (U/V)
    Cr19 = C19R.rollout_coef(coef, np.asarray(w_R, np.float64))
    Cr = coef_c26(Cr19, coef, alpha_rh)
    P = R.assemble_coef([SLOT, ZA, LGBR, AR], Cr, H0, tte)
    dayi = {x: i for i, x in enumerate(ted)}
    drow = np.array([dayi[x] for x in A.day_of(tte)])
    delta_day = kappa * np.maximum(0.0, dte - d0)
    shift = np.zeros((len(tte), 4))
    for b, hh in enumerate(range(0, 24, 3)):
        m = hte == hh
        for v in GATE_VARS:
            w0 = Cr[b, v, 0] / (1 - alpha[v]) if b == 0 else Cr[b, v, 0]
            s = np.minimum(delta_day[drow[m]], w0)
            shift[m, v] = s * ((1 - alpha[v]) if b == 0 else 1.0)
    G = (ZA - SLOT)
    for v in GATE_VARS:
        P[sc, ..., v] += (shift[sc, v][:, None, None] * G[sc, ..., v]).astype(np.float32)
    del G
    assert np.isfinite(P[sc]).all()
    info = {"coef": Cr.tolist(), "coef_c19": Cr19.tolist(), "n_days_d_gt_d0": int((dte > d0).sum()),
            "mean_shift_scored": shift[sc].mean(0).tolist(), "max_shift_scored": shift[sc].max(0).tolist()}
    return P, info


def row_hours(ids, tte):
    """Scored hour of each submission row (id 'AAAAMMDDHH_row_col'), with the row mapping of c20dm_repro.d_rows."""
    import pandas as pd
    from common import hours
    pos = {k: i for i, k in enumerate(tte)}
    ti = pd.Series(ids).str.split("_", expand=True)[0].map(pos).values
    assert not np.isnan(ti.astype(float)).any()
    return hours(tte[ti.astype(int)])


def lam_rows_c26m2(lam, hrow):
    """Per-row lambdas of C26m2 (t83_build.py): RH lam RH_00 at 00 UTC and RH_03_21 at 03..21 UTC, V lam V."""
    return {"RH": np.where(hrow == 0, lam["RH_00"], lam["RH_03_21"]), "V": lam["V"]}


def d_stats83(Drow, hrow):
    """The T83 'D_stats' line: mean D of RH at 00 UTC, of RH at 03..21 UTC and of V over the submission rows."""
    return {"mean_D_RH00": float(Drow[hrow == 0, 0].mean()), "mean_D_RH03": float(Drow[hrow != 0, 0].mean()),
            "mean_D_V": float(Drow[:, 3].mean())}


def shifted(base_df, Drow, lam_rows):
    """t83_build.shifted: base + lam D with per-row lambdas {var: (N,) or scalar} (missing variables 0), rounded to 3
    decimals, RH clipped afterwards.  Returns (DataFrame with the base's ids, number of RH values clipped)."""
    import pandas as pd
    sub = pd.DataFrame({"id": base_df["id"]})
    clip = 0
    for k, v in enumerate(VARS):
        x = base_df[v].to_numpy(np.float64)
        lv = lam_rows.get(v, 0.0)
        x = x + lv * Drow[:, k] if np.any(lv != 0) else x.copy()
        x = np.round(x, 3)
        if v == "RH":
            clip = int(((x < 0) | (x > 100)).sum())
            x = np.clip(x, 0, 100)
        sub[v] = x
    return sub, clip
