"""C20dm for TARGET C20dm of train/submission_notebook.ipynb (T81): C20d plus the C19m period-mean shift.

  C20dm = C20d + sum_v lam_v * D_v, rounded to 3 decimals, RH clipped to [0, 100] afterwards
    lam   = RH -0.2534, T 0, U 0, V +0.1102: the vertex of the T63 public-leaderboard probes (L110; only RH and V kept)
    D_v   = mean over the test days of (ZOOA1 - SLOT) per scored hour x pixel, variable v, from the C19 members
            (ZOOA1 = zoo5 a1, SLOT = 0.5 ens20 + 0.5 Da), broadcast over the test days

The functions below are the D block and the `shifted` function of train/exp/t66/t66_build.py main() (which reuse
train/exp/t63/t63_build.py: D_v, the row mapping and the emit rounding/clip), turned into functions with the same
steps, order and dtypes.  t66_build.py reads the scored rows from bh-t62-build; here the notebook's full test rows are
restricted to the scored hours first (row-wise identical).  The shift is applied to the C20d submission as written by
common.write_submission and read back with pandas, exactly as t66_build.py applies it to C20d.csv.  Nothing is tuned.
"""
import numpy as np

VARS = ("RH", "T", "U", "V")


def period_mean_d(ZOOA1, SLOT, tte):
    """D (8, 70, 35, 4) float64: per scored hour slot b (00, 03, ..., 21 UTC) the mean over the test days of
    ZOOA1 - SLOT (t66_build.py '# ---- 2.': G = ZOOA1 - SLOT in float64, mean over the rows of each hour)."""
    from common import hours
    sc = hours(tte) % 3 == 0
    ts = tte[sc]
    hs = hours(ts)
    G = ZOOA1[sc].astype(np.float64) - SLOT[sc].astype(np.float64)
    ndays = [int((hs == hh).sum()) for hh in range(0, 24, 3)]
    assert len(set(ndays)) == 1, ndays
    D = np.stack([G[hs == hh].mean(0) for hh in range(0, 24, 3)])
    del G
    assert np.isfinite(D).all()
    return D, ndays[0]


def d_rows(D, ids, tte):
    """D broadcast to the submission rows (N, 4): id 'AAAAMMDDHH_row_col' -> D[hour // 3, row, col]
    (the row mapping of common.write_submission, as t63_build.py / t66_build.py)."""
    import pandas as pd
    from common import hours
    pos = {k: i for i, k in enumerate(tte)}
    parts = pd.Series(ids).str.split("_", expand=True)
    ti = parts[0].map(pos).values
    assert not np.isnan(ti.astype(float)).any()
    ti = ti.astype(int)
    return D[hours(tte[ti]) // 3, parts[1].astype(int).values, parts[2].astype(int).values, :]


def d_stats(Drow):
    """Per variable <D, D>/N and mean D over the submission rows (the T63 'D stats' log line)."""
    N = len(Drow)
    return {v: {"DD_over_N": float(Drow[:, k] @ Drow[:, k] / N), "mean_D": float(Drow[:, k].mean())}
            for k, v in enumerate(VARS)}


def shifted(base_df, Drow, lam):
    """t66_build.py `shifted` (t63_build.py emit): base + lam_v D_v, rounded to 3 decimals, RH clipped afterwards.
    Returns (DataFrame with the base's ids, number of RH values clipped)."""
    import pandas as pd
    sub = pd.DataFrame({"id": base_df["id"]})
    clip = 0
    for k, v in enumerate(VARS):
        x = base_df[v].to_numpy(np.float64)
        x = x + lam[v] * Drow[:, k] if lam[v] != 0 else x.copy()
        x = np.round(x, 3)
        if v == "RH":
            clip = int(((x < 0) | (x > 100)).sum())
            x = np.clip(x, 0, 100)
        sub[v] = x
    return sub, clip
