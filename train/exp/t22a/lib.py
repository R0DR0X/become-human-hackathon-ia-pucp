"""T22a shared pieces: fold context (C11b-analog members with the 00 UTC fix), error Gram helpers, analog search.

Protocol = T21 (train/exp/fam2/t21_eval.py): folds V1 (June held out, members trained before June) and VM (May held
out, members trained Feb-Apr); every member gets the 00 UTC wind fix (alpha 0.5, t8_eval.wind_map fitted on the
fold's training hours) before blending, so fix(blend) = blend(fix(members)) for weights summing to 1, and any blend
score is exact from the per-variable error Gram matrices on the scored hours.

Analog pools (no leakage): for V1 the pool is every non-June training hour (= before June); for VM the pool is every
non-May training hour ("nomay": Feb-Apr + June, the rule given for T22a) or, as a sensitivity, the forward-chain pool
("fwd": Feb-Apr only, the hours the VM members were trained on).  For the test, the pool is every training hour.
Residual modes need a base prediction on the pool hours:
  raw   : analog mean of the WRF field
  res   : GFS_interp(target) + analog mean of (WRF - GFS_interp)
  ridge : FBn3(target) + analog mean of (WRF - FBn3_oof), FBn3_oof from train/exp/out/t23/FBn3oof_<ctx>.npz
          (training rows out-of-fold by 5 date blocks inside the context's training rows; other rows by the
          context's fold ridge).  Context: V1 -> v1, VM -> vm (its June rows are predicted by the Feb-Apr ridge, so
          they are out-of-sample too), test -> full.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "fam2"))
import numpy as np
from common import load, splits, scored, hours, gfs_to_wrf, lag_index, C, VARS
from t8_eval import BASE, wind_map, apply_fix, mean_of
from fam_eval import member

OUT = os.path.join(HERE, "..", "out", "t22a")
T23 = os.path.join(HERE, "..", "out", "t23")
FOLDS = ("V1", "VM")
TAG = {"V1": "v1", "VM": "vm", "full": "full"}


def scores(G, Wf):
    """Official score per row of member weights Wf (K, k) (ens weight = 1 - sum), from Gram G (4, 1+k, 1+k)."""
    W = np.concatenate([1 - Wf.sum(1, keepdims=True), Wf], 1)
    r = np.sqrt(np.maximum(np.einsum("ki,vij,kj->kv", W, G, W), 0)) / C
    return 1 - r.mean(1)


def scores_pv(G, Wf):
    """Per-variable r = RMSE/C for each row of weights (K, k) -> (K, 4)."""
    W = np.concatenate([1 - Wf.sum(1, keepdims=True), Wf], 1)
    return np.sqrt(np.maximum(np.einsum("ki,vij,kj->kv", W, G, W), 0)) / C


def grid(k, step=0.01, hi=1.0):
    import itertools
    g = np.arange(0, hi + 1e-9, step)
    return np.array([w for w in itertools.product(g, repeat=k) if sum(w) <= 1 + 1e-9])


class Data:
    """Everything loaded once: raw GFS (train+test), WRF, interpolated GFS, times."""

    def __init__(self):
        d = load()
        self.d = d
        self.ttr, self.tte = d["ttr"], d["tte"]
        self.tall = np.concatenate([self.ttr, self.tte])
        self.ntr, self.N = len(self.ttr), len(self.tall)
        self.Xall = np.concatenate([d["Xtr"], d["Xte"]])                      # (N,17,13,4) float32
        self.Gall = gfs_to_wrf(self.Xall, d).astype(np.float32)               # (N,70,35,4)
        self.Y = d["Ytr"]                                                     # (ntr,70,35,4)
        self.hall = hours(self.tall)
        self.gi = np.abs(d["wlat"][:, None] - d["glat"][None]).argmin(1)
        self.gj = np.abs(d["wlon"][:, None] - d["glon"][None]).argmin(1)
        self._lag = {}

    def lagidx(self, lags):
        """(N, len(lags)) index into the concatenated rows; train and test indexed separately (as fam_b)."""
        key = tuple(lags)
        if key not in self._lag:
            self._lag[key] = np.concatenate([lag_index(self.ttr, list(lags)),
                                             lag_index(self.tte, list(lags)) + self.ntr])
        return self._lag[key]

    def oof(self, ctx):
        z = np.load(f"{T23}/FBn3oof_{TAG[ctx]}.npz")
        assert str(z["split"]) == ctx and (z["t"] == self.tall).all()
        return z["P"]                                                         # float16 (N,70,35,4)


def pool_rows(D, fold, vm_pool="nomay"):
    t = D.ttr
    if fold == "test":
        return np.arange(D.ntr)
    tr, va = splits(t)[fold]
    if fold == "VM" and vm_pool == "nomay":
        return np.where(~va)[0]
    return np.where(tr)[0]


class Fold:
    """Validation context of one fold: targets, fixed reference members (ens, FBn3) errors on scored hours."""

    def __init__(self, D, fold):
        self.fold = fold
        t, Y = D.ttr, D.Y
        tr, va = splits(t)[fold]
        self.tr, self.va = tr, va
        self.vrows = np.where(va)[0]
        self.tv = t[va]
        self.sm = scored(self.tv)
        self.srows = self.vrows[self.sm]                                       # scored validation rows
        Xg = D.Gall[:D.ntr]
        self.lin = wind_map(Xg, t, Y, tr, (0,))(Xg[va], self.tv)              # (nv,70,35,2)
        self.Yv = Y[va]
        ens = mean_of(BASE[fold])
        fb = member("FBn3", fold)[0]
        self.ens, self.fb = ens, fb
        self.E = [self.err(ens), self.err(fb)]                                # fixed-member errors (scored hours)

    def fix(self, P):
        return apply_fix(P, self.tv, self.lin, 0.5)

    def err(self, P):
        """Error of fix(P) on the scored validation hours, float32 (S,70,35,4). P covers all validation rows."""
        return (self.fix(P)[self.sm] - self.Yv[self.sm]).astype(np.float32)

    def err_scored(self, Ps):
        """Same for a prediction Ps that covers only the scored rows (fix applied on the scored rows)."""
        P = Ps.copy()
        m = hours(self.tv[self.sm]) == 0
        P[m, ..., 2:4] = 0.5 * P[m, ..., 2:4] + 0.5 * self.lin[self.sm][m]
        return (P - self.Yv[self.sm]).astype(np.float32)

    def gram(self, extra):
        """Gram (4, 2+k, 2+k) of [ens, FBn3, *extra] errors."""
        E = self.E + list(extra)
        n = len(E)
        G = np.empty((4, n, n))
        for i in range(n):
            for j in range(i, n):
                g = np.einsum("srcv,srcv->v", E[i], E[j], dtype=np.float64) / np.prod(E[i].shape[:3])
                G[:, i, j] = G[:, j, i] = g
        return G

    def cross(self, e):
        """Gram column of a new error e against [ens, FBn3, e] -> (4, 3)."""
        n = np.prod(e.shape[:3])
        return np.stack([np.einsum("srcv,srcv->v", E, e, dtype=np.float64) / n for E in self.E + [e]], 1)


def tiles(nr, nc):
    """Partition of the 70x35 WRF grid into nr x nc tiles -> list of (row_slice, col_slice)."""
    rs = np.array_split(np.arange(70), nr)
    cs = np.array_split(np.arange(35), nc)
    return [(r, c) for r in rs for c in cs]


def tile_features(D, rows, lags, tile, margin):
    """Raw GFS features of a tile: the GFS cells nearest to the tile's pixels, +- margin cells, 4 vars, lags.
    Returns (len(rows), n_cells * len(lags), 4)."""
    r, c = tile
    i0, i1 = max(D.gi[r].min() - margin, 0), min(D.gi[r].max() + margin, 16)
    j0, j1 = max(D.gj[c].min() - margin, 0), min(D.gj[c].max() + margin, 12)
    li = D.lagidx(lags)[rows]
    parts = [D.Xall[li[:, k], i0:i1 + 1, j0:j1 + 1].reshape(len(rows), -1, 4) for k in range(len(lags))]
    return np.concatenate(parts, 1)


def analog_idx(D, pool, targets, lags, tile, margin, vw, window, kmax):
    """Indices (into `pool`) of the kmax nearest pool hours per target, sorted by distance.
    Distance = sum over features of vw[var] * ((x - x') / sd)^2, sd = pool std per feature; only pool hours whose
    hour of day is within +-window h (circular) of the target's.  vw: (4,) predictor-variable weights."""
    Fp = tile_features(D, pool, lags, tile, margin)
    Ft = tile_features(D, targets, lags, tile, margin)
    mu, sd = Fp.mean(0), Fp.std(0) + 1e-6
    s = np.sqrt(np.asarray(vw, np.float32))[None, None] / sd
    A = ((Fp - mu) * s).reshape(len(pool), -1).astype(np.float32)
    B = ((Ft - mu) * s).reshape(len(targets), -1).astype(np.float32)
    Dm = (B ** 2).sum(1)[:, None] + (A ** 2).sum(1)[None] - 2 * B @ A.T                   # (nt, np)
    hp, ht = D.hall[pool], D.hall[targets]
    dh = np.abs(ht[:, None] - hp[None]) % 24
    dh = np.minimum(dh, 24 - dh)
    Dm[dh > window] = np.inf
    k = min(kmax, int((dh <= window).sum(1).min()))
    I = np.argpartition(Dm, k - 1, axis=1)[:, :k]
    o = np.take_along_axis(Dm, I, 1).argsort(1)
    return np.take_along_axis(I, o, 1), np.take_along_axis(np.take_along_axis(Dm, I, 1), o, 1)
