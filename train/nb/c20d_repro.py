"""C20d for TARGET C20d of train/submission_notebook.ipynb (T79): C19 plus the T66 dry-regime zoo member add_tau10,
run on the notebook's members.

  C20d = C19 (train/nb/c19_repro.py) with the zoo slot at 03..21 UTC = (5 ZOOA1 + DRY_tau10) / 6, RH clipped;
         the U/V distance gate moves weight from the U-Net slot to this zoo slot; everything else as C19.
    DRY_tau10 = zoo5 a1 (HLc5, HLd_tau30, HLg_lag6, HLf_lag0 in mode a1 + GLtau30) refitted on all training days with
                the extra row weight e(t) = 1 from 2024-05-26 00 UTC on and exp(-(onset - t) / 10 d) before
                (t66_lib.member66, "tau10"); RH-clipped mean of the 5 refitted members (t66_lib.mean_members)

Code: a byte copy of train/exp/t66/t66_lib.py in train/nb/c20d/ (sha256 checked against the "c20d" entry of
models/manifest.json).  dry_zoo below is the '# ---- 3. zoo refit on all training days' block of
train/exp/t66/t66_build.py turned into a function (same steps, same order, same dtypes), on the notebook's full test
rows instead of the scored rows that t66_build.py reads from bh-t62-build (row-wise identical); the assembly is
c19_repro.assemble_c19 with ZOOA1 replaced, as t66_build.py does with t63_build.rebuild_c19.  Nothing is tuned here.
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COPIES = os.path.join(HERE, "c20d")
if COPIES not in sys.path:
    sys.path.insert(0, COPIES)
import t66_lib as D6  # noqa: E402  (byte copy of train/exp/t66/t66_lib.py)


def dry_zoo(ctx, tte, ZOOA1, config, log=print):
    """The C20d zoo slot ZN (full test rows, as ZOOA1), as the '# ---- 3.' block of t66_build.py: member66 refits
    "base" (checked against ZOOA1 at 03..21 UTC, as t66_build.py) and the dry variant of `config` (add_x or rep_x).
    00 UTC rows and unscored rows stay ZOOA1.  Returns (ZN, info)."""
    import zoo
    from common import hours
    assert config in D6.ORDER, config
    use, x = config.split("_")
    hte = hours(tte)
    m03 = (hte % 3 == 0) & (hte != 0)
    tz = time.time()
    tri, pri = ctx.rows("full")
    assert (ctx.t[pri] == tte).all()
    base, dry, secs = [], [], {}
    for n in D6.Z5:
        t1 = time.time()
        o = D6.member66(ctx, tri, pri, ["base", x], **zoo.ZOO[n])
        base.append(o["base"][m03])
        dry.append(o[x][m03])
        secs[n] = round(time.time() - t1, 1)
        log(f"member66 {n} {secs[n]} s")
        del o
    ZA = ZOOA1
    zb = D6.mean_members(base)
    info = {"config": config, "seconds": secs, "minutes": round((time.time() - tz) / 60, 2),
            "base_vs_ZOOA1_03_21_max_abs": np.abs(zb - ZA[m03]).max((0, 1, 2)).tolist()}
    del zb, base
    assert max(info["base_vs_ZOOA1_03_21_max_abs"]) < 1e-2, info
    Dx = D6.mean_members(dry)
    del dry
    ZN = ZA.copy()
    if use == "add":
        ZN[m03] = D6.clip_rh((np.float32(5) * ZA[m03] + Dx) / np.float32(6))
    else:
        ZN[m03] = Dx
    assert np.isfinite(ZN[hte % 3 == 0]).all()
    info["DRY_minus_ZOOA1_03_21_mean"] = (Dx - ZA[m03]).mean((0, 1, 2)).tolist()
    info["DRY_minus_ZOOA1_03_21_mean_abs"] = np.abs(Dx - ZA[m03]).mean((0, 1, 2)).tolist()
    info["ZN_minus_ZOOA1_03_21_mean_abs"] = np.abs(ZN[m03] - ZA[m03]).mean((0, 1, 2)).tolist()
    return ZN, info
