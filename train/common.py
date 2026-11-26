"""Shared data loading, official metric, and temporal splits for experiments."""
import glob
import numpy as np
import pandas as pd

VARS = ["RH", "T", "U", "V"]
# Official normalizers: climatology RMSE on the test set (from the organizers' validation notebook).
C = np.array([25.360, 2.0652, 2.6776, 2.0876], dtype=np.float64)


def find(name):
    hits = (glob.glob(f"/kaggle/input/**/{name}", recursive=True)
            + glob.glob(f"../data/**/{name}", recursive=True)
            + glob.glob(f"data/**/{name}", recursive=True)
            + glob.glob(f"/content/**/{name}", recursive=True))
    assert hits, f"missing {name}"
    return hits[0]


def load():
    tr, te, st = (np.load(find(f)) for f in ("train.npz", "test.npz", "static.npz"))
    return dict(
        Xtr=tr["X"].astype(np.float32), Ytr=tr["Y"].astype(np.float32), ttr=tr["times"].astype(str),
        Xte=te["X"].astype(np.float32), tte=te["times"].astype(str),
        dem=st["dem"].astype(np.float32),
        glat=st["gfs_lats"], glon=st["gfs_lons"], wlat=st["wrf_lats"], wlon=st["wrf_lons"],
    )


def hours(t):
    return np.array([int(k[-2:]) for k in t])


def scored(t):
    """Mask of the hours the leaderboard scores (every 3 h, UTC)."""
    return hours(t) % 3 == 0


def score(pred, true, t=None):
    """Official score. If t is given, only scored hours are used."""
    if t is not None:
        m = scored(t)
        pred, true = pred[m], true[m]
    rmse = np.sqrt(((pred.astype(np.float64) - true) ** 2).mean(axis=(0, 1, 2)))
    return 1 - (rmse / C).mean(), dict(zip(VARS, rmse.round(3)))


def splits(t):
    """Temporal validation splits: VM = May (train Feb-Apr), V1 = June, V2 = June 16-30."""
    return {
        "VM": (t < "2024050100", (t >= "2024050100") & (t < "2024060100")),   # forward-chain fold: May
        "V1": (t < "2024060100", t >= "2024060100"),
        "V2": (t < "2024061600", t >= "2024061600"),
    }


def interp_matrix(src_lat, src_lon, dst_lat, dst_lon):
    """Bilinear interpolation matrix W, so that dst = W @ src.ravel() (src lat may be descending)."""
    def axis_weights(src, dst):
        order = np.argsort(src)
        s = src[order]
        A = np.zeros((len(dst), len(src)))
        for i, d in enumerate(dst):
            j = np.clip(np.searchsorted(s, d) - 1, 0, len(s) - 2)
            w = (d - s[j]) / (s[j + 1] - s[j])
            A[i, order[j]] += 1 - w
            A[i, order[j + 1]] += w
        return A
    Ay = axis_weights(np.asarray(src_lat, float), np.asarray(dst_lat, float))
    Ax = axis_weights(np.asarray(src_lon, float), np.asarray(dst_lon, float))
    return np.einsum("ij,kl->ikjl", Ay, Ax).reshape(len(dst_lat) * len(dst_lon), -1)


def gfs_to_wrf(X, d):
    """Bilinearly interpolate GFS (n,17,13,4) to the WRF grid (n,70,35,4), WRF row 0 = south."""
    W = interp_matrix(d["glat"], d["glon"], d["wlat"], d["wlon"]).astype(np.float32)
    n = X.shape[0]
    out = np.einsum("pq,nqv->npv", W, X.reshape(n, -1, 4))
    return out.reshape(n, len(d["wlat"]), len(d["wlon"]), 4)


def lag_index(t, lags):
    """For each sample, index of the sample at t+lag (nearest available fallback). Returns (n, len(lags))."""
    ts = pd.to_datetime(t, format="%Y%m%d%H")
    pos = {k: i for i, k in enumerate(ts)}
    idx = np.empty((len(t), len(lags)), dtype=np.int64)
    for i, k in enumerate(ts):
        for j, lag in enumerate(lags):
            cand = pos.get(k + pd.Timedelta(hours=lag))
            if cand is None:  # fall back towards lag 0
                step = -1 if lag > 0 else 1
                l = lag
                while cand is None and l != 0:
                    l += step
                    cand = pos.get(k + pd.Timedelta(hours=l))
                cand = i if cand is None else cand
            idx[i, j] = cand
    return idx


def write_submission(P, tte, path="submission.csv"):
    sample = pd.read_csv(find("sample_submission.csv"))
    pos = {k: i for i, k in enumerate(tte)}
    parts = sample["id"].str.split("_", expand=True)
    ti = parts[0].map(pos).values
    r = parts[1].astype(int).values
    c = parts[2].astype(int).values
    sub = pd.DataFrame({"id": sample["id"]})
    for k, v in enumerate(VARS):
        sub[v] = P[ti, r, c, k].round(3)
    sub.to_csv(path, index=False)
    return sub
