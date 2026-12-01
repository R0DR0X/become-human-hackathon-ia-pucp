"""C19 for TARGET C19 of train/submission_notebook.ipynb (T64): the three pre-registered pieces that T62
(train/exp/t62/t62_build.py) put on top of C18a, run on the notebook's members.

  C19 = assemble_coef([SLOT, ZOOA1, LGBR, AR], rollout_coef(C17b coef, w_R), H0) + U/V distance gate
    SLOT  = the C18a U-Net slot (0.5 ens20 + 0.5 Da)                       (notebook section 5b)
    LGBR, H0, C17b coef                                                     (notebook sections 7c, 8; manifest "c17b")
    AR    = T58 rollout member: linear autoregressive rollout in the top-75 PC space from the 00 UTC model
            (t58_lib.ar_member on fold "full", as t62_build.py / t60_build.py)
    w_R   = rollout weight per variable RH 0.15, T 0.15, U 0, V 0.10, taken proportionally from the other slots
    ZOOA1 = zoo5 with the 4 hour-local members refitted at 03..21 UTC by zoo43.member43 mode a1 (non-circular
            |hour - h|, 00 UTC rows excluded from the fits); GLtau30 = the t29 member; 00 UTC rows = zoo5
    gate  = per test day d = Mahalanobis distance of the day's domain-mean interpolated GFS (U, V) from all training
            days; for U and V the slot weight moves to zoo by min(w0_slot, kappa * max(0, d - d0)), kappa 0.12, d0 1.5
            (at 00 UTC scaled by 1 - alpha)

Code: the rollout and the distance come from byte copies of train/exp/t58/t58_lib.py and train/exp/t58/t54_lib.py,
the a1 refit from a byte copy of train/exp/t43/zoo43.py, all in train/nb/c19/ (sha256 checked against the "c19" entry
of models/manifest.json).  The functions below are the C19 blocks of t62_build.py main() turned into functions (same
steps, same order, same dtypes); nothing is tuned here.
"""
import hashlib, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COPIES = os.path.join(HERE, "c19")
if COPIES not in sys.path:
    sys.path.insert(0, COPIES)
import t58_lib as T  # noqa: E402  (byte copy of train/exp/t58/t58_lib.py)
import t54_lib as A  # noqa: E402  (byte copy of train/exp/t58/t54_lib.py)
import zoo43  # noqa: E402  (byte copy of train/exp/t43/zoo43.py)

HL4 = ["HLc5", "HLd_tau30", "HLg_lag6", "HLf_lag0"]
Z5 = ["HLc5", "HLd_tau30", "HLg_lag6", "GLtau30", "HLf_lag0"]
GATE_VARS = (2, 3)


def check_copies(root, files):
    """files {repository path of the copy: sha256} from the manifest; every copy must match."""
    for f, sha in files.items():
        with open(os.path.join(root, f), "rb") as fh:
            got = hashlib.sha256(fh.read()).hexdigest()
        assert got == sha, f"{f}: sha256 {got} differs from the manifest"


def context():
    """zoo.Context on a fresh load of the official data, as t62_build.py (zoo.Context())."""
    import zoo
    return zoo.Context()


def rollout_coef(coef, wv):
    """(8, 4, 5) on [SLOT, zoo, LGBr, AR, h00]: rollout weight wv[v] taken proportionally from the other slots
    (t62_build.rollout_coef)."""
    alpha = coef[0, :, 3]
    Cr = np.zeros((8, 4, 5))
    for v in range(4):
        Cr[:, v, :3] = (1 - wv[v]) * coef[:, v, :3]
        Cr[1:, v, 3] = wv[v]
        Cr[0, v, 3] = wv[v] * (1 - alpha[v])
        Cr[:, v, 4] = coef[:, v, 3]
    assert np.allclose(Cr[1:, :, :4].sum(2), 1) and np.allclose(Cr[0].sum(1), 1)
    return Cr


def rollout_test(ctx, tte, ZOO5, h00_model):
    """AR (T58 rollout) on the test period, as the '# ---- AR' block of t62_build.py: NaN outside the scored hours,
    RH clipped.  Returns (AR, info)."""
    import h00 as H
    from common import hours
    sc = hours(tte) % 3 == 0
    ta = time.time()
    assert (ctx.t[ctx.ntr:] == tte).all() and len(ctx.t) - ctx.ntr == len(tte)
    Xg = ctx.G[:ctx.ntr].reshape(ctx.ntr, 70, 35, 4)
    li = ctx.lag_rows(A.AR_LAGS)
    B, out, info = T.ar_member(ctx, ctx.d, Xg, "full", h00_model, li, H)
    Par, nfill = T.ar_fields(B, out, tte[sc], ZOO5[sc])
    Par[..., 0] = np.clip(Par[..., 0], 0, 100)
    assert np.isfinite(Par).all()
    AR = np.full_like(ZOO5, np.nan)
    AR[sc] = Par
    del Xg, B, out, Par
    info["scored_rows_filled_with_zoo5"] = nfill
    info["seconds"] = round(time.time() - ta, 1)
    info.pop("inner_days", None)
    return AR, info


def zoo_a1(ctx, tte, ZOO5, log=print):
    """ZOOA1, as the '# ---- (2) zoo5 a1' block of t62_build.py; asserts the built-in check (a1 == t29 at 09/12/15
    UTC, so ZOOA1 == ZOO5 there).  Returns (ZOOA1, info)."""
    import zoo
    from common import hours
    hte = hours(tte)
    sc = hte % 3 == 0
    tz = time.time()
    tri, pri = ctx.rows("full")
    assert (ctx.t[pri] == tte).all()
    Ms, secs = {}, {}
    for n in HL4:
        t1 = time.time()
        R_, _ = zoo43.member43(ctx, tri, pri, ("a1",), **zoo.ZOO[n])
        Ms[n] = R_["a1"]
        secs[n] = round(time.time() - t1, 1)
        log(f"zoo a1 {n} {secs[n]} s")
    t1 = time.time()
    Ms["GLtau30"] = zoo.member(ctx, tri, pri, **zoo.ZOO["GLtau30"])
    secs["GLtau30"] = round(time.time() - t1, 1)
    m03 = sc & (hte != 0)
    ZA = ZOO5.copy()
    Z = sum(Ms[k][m03].astype(np.float32) for k in Z5) / np.float32(5)
    Z[..., 0] = np.clip(Z[..., 0], 0, 100)
    ZA[m03] = Z
    del Z, Ms
    assert np.isfinite(ZA[sc]).all()
    chk = np.isin(hte, (9, 12, 15))
    info = {"seconds": secs, "minutes": round((time.time() - tz) / 60, 2),
            "check_09_12_15_max_abs_vs_ZOO5": np.abs(ZA[chk] - ZOO5[chk]).max((0, 1, 2)).tolist(),
            "mean_abs_vs_ZOO5_03_21": np.abs(ZA[m03] - ZOO5[m03]).mean((0, 1, 2)).tolist()}
    assert max(info["check_09_12_15_max_abs_vs_ZOO5"]) < 1e-2, info
    return ZA, info


def gate_distance(ctx, ttr, tte):
    """Per test day d (U, V), as the '# ---- (3) U/V distance' block of t62_build.py.  Returns (d_test, test days)."""
    dm = A.daily_domain_mean(ctx.G, ctx.t)
    trd = sorted(set(A.day_of(ttr)))
    ted = sorted(set(A.day_of(tte)))
    trX = np.array([dm[x][list(GATE_VARS)] for x in trd])
    teX = np.array([dm[x][list(GATE_VARS)] for x in ted])
    return A.mahalanobis(teX, trX), ted


def assemble_c19(R, SLOT, ZA, LGBR, AR, coef, w_R, kappa, d0, H0, tte, dte, ted):
    """C19 = assemble_coef([SLOT, ZA, LGBR, AR], rollout_coef(coef, w_R), H0) + the U/V distance gate, as the
    '# ---- C19' block of t62_build.py (R = bh_repro).  Returns (P, info)."""
    from common import hours
    hte = hours(tte)
    sc = hte % 3 == 0
    coef = np.asarray(coef, np.float64)
    assert coef.shape == (8, 4, 4)
    alpha = coef[0, :, 3]
    Cr19 = rollout_coef(coef, np.asarray(w_R, np.float64))
    P19 = R.assemble_coef([SLOT, ZA, LGBR, AR], Cr19, H0, tte)
    dayi = {x: i for i, x in enumerate(ted)}
    drow = np.array([dayi[x] for x in A.day_of(tte)])
    delta_day = kappa * np.maximum(0.0, dte - d0)
    shift = np.zeros((len(tte), 4))
    for b, hh in enumerate(range(0, 24, 3)):
        m = hte == hh
        for v in GATE_VARS:
            w0 = Cr19[b, v, 0] / (1 - alpha[v]) if b == 0 else Cr19[b, v, 0]
            s = np.minimum(delta_day[drow[m]], w0)
            shift[m, v] = s * ((1 - alpha[v]) if b == 0 else 1.0)
    G = (ZA - SLOT)
    for v in GATE_VARS:
        P19[sc, ..., v] += (shift[sc, v][:, None, None] * G[sc, ..., v]).astype(np.float32)
    del G
    assert np.isfinite(P19[sc]).all()
    info = {"coef": Cr19.tolist(), "n_days_d_gt_d0": int((dte > d0).sum()),
            "mean_shift_scored": shift[sc].mean(0).tolist(), "max_shift_scored": shift[sc].max(0).tolist()}
    return P19, info
