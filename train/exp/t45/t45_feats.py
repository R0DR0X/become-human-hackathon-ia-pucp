"""T45: physics feature table per (row, WRF pixel) for the residual models on Y - zoo5 (CatBoost, TabPFN).

Rows are the concatenated train + test hours (common.load order); pixel index p = i * 35 + j (WRF row-major, row 0 =
south, as common.gfs_to_wrf).  The zoo5 base of a row comes from the T45 causal out-of-fold file (t45_base.py):
zoo5 = gfs_to_wrf(X) + D.  Every feature is a function of the official GFS inputs, the official DEM and the zoo5 base
only (no WRF of the predicted row).

Features (145, float32):
  z5_<v>                zoo5 base prediction, 4 variables
  g<lag>_<v>            bilinear GFS at the pixel, lags -1, 0, +1 h (12; lags per period as common.lag_index)
  n<lag>_<di><dj>_<v>   raw 3x3 GFS cells around the pixel's nearest GFS cell, lags -1, 0, +1 (108; as T22b LGBr)
  td, q                 dew point (K) and specific humidity (g/kg) from the bilinear GFS T, RH (Magnus/Bolton es)
                        with the pressure of the pixel's DEM height (standard atmosphere)
  tadv, eadv            -u.grad(T) (K/h) and -u.grad(e) (hPa/h, vapour pressure) on the 17x13 GFS grid, then bilinear
  div, vort             du/dx + dv/dy and dv/dx - du/dy (1e-5 / s) of the GFS 10 m wind on the GFS grid, then bilinear
  dtr, rhr              the same UTC day's max - min of the bilinear GFS T and RH at the pixel
  lcl_hdiff             125 * (T - Td) (LCL height, m) - HDIFF
  sx                    Winstral-type upwind shelter: max over 3, 6, 9, 12 km upwind of atan((z(d) - z0) / d) along
                        the GFS wind direction at the pixel (8 sectors of 45 deg, DEM bilinear)
  upslope               u . grad(z) of the bilinear GFS wind (m/s)
  spd                   GFS wind speed at the pixel
  cyc_age, hour         hour mod 6 (GFS cycle age) and the UTC hour
  dem, hdiff, slope, asp_sin, asp_cos, tpi3, tpi9   static terrain (HDIFF as unet.py --hdiff / T22b; TPI = DEM - mean
                        over 3x3 and 7x7 WRF cells, about +-3 and +-9 km)
PFN_FEATURES is the compact 27-feature subset used by TabPFN (hour and cycle age are constant within its tables).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates, uniform_filter
from common import gfs_to_wrf, hours, lag_index, interp_matrix, VARS

NP = 70 * 35
LAGS = (-1, 0, 1)
OFF = (-1, 0, 1)
DERIVED = ["td", "q", "tadv", "eadv", "div", "vort", "dtr", "rhr", "lcl_hdiff", "sx", "upslope", "spd"]
STATIC = ["dem", "hdiff", "slope", "asp_sin", "asp_cos", "tpi3", "tpi9"]
NAMES = ([f"z5_{v}" for v in VARS] + [f"g{l}_{v}" for l in ("m1", "0", "p1") for v in VARS]
         + [f"n{l}_{di + 1}{dj + 1}_{v}" for l in ("m1", "0", "p1") for di in OFF for dj in OFF for v in VARS]
         + DERIVED + ["cyc_age", "hour"] + STATIC)
PFN_FEATURES = [f"z5_{v}" for v in VARS] + [f"g0_{v}" for v in VARS] + DERIVED + STATIC


def esat(tc):
    """Saturation vapour pressure (hPa) over water, Bolton (1980); tc in deg C."""
    return 6.112 * np.exp(17.67 * tc / (tc + 243.5))


def hdiff_of(d):
    """DEM minus the bilinear GFS-box-mean DEM (same construction as train/exp/t22b/t22b_lgb.py)."""
    dem = d["dem"].astype(np.float64)
    gi = np.abs(d["wlat"][:, None] - d["glat"][None]).argmin(1)
    gj = np.abs(d["wlon"][:, None] - d["glon"][None]).argmin(1)
    box = np.full((len(d["glat"]), len(d["glon"])), np.nan)
    for i in np.unique(gi):
        for j in np.unique(gj):
            m = (gi[:, None] == i) & (gj[None, :] == j)
            if m.any():
                box[i, j] = dem[m].mean()
    ok = np.argwhere(~np.isnan(box))
    for i, j in np.argwhere(np.isnan(box)):
        k = ok[np.abs(ok - [i, j]).sum(1).argmin()]
        box[i, j] = box[k[0], k[1]]
    return dem - (interp_matrix(d["glat"], d["glon"], d["wlat"], d["wlon"]) @ box.ravel()).reshape(dem.shape), gi, gj


def winstral(dem, dy, dx, dists=(3000., 6000., 9000., 12000.)):
    """(8, NP) upwind shelter for wind FROM sector k (k * 45 deg, clockwise from north)."""
    ii, jj = np.meshgrid(np.arange(dem.shape[0]), np.arange(dem.shape[1]), indexing="ij")
    out = np.empty((8, NP))
    for k in range(8):
        th = np.deg2rad(45 * k)
        best = np.full(dem.shape, -np.inf)
        for dd in dists:
            zi = map_coordinates(dem, [ii + dd * np.cos(th) / dy, jj + dd * np.sin(th) / dx], order=1, mode="nearest")
            best = np.maximum(best, np.arctan((zi - dem) / dd))
        out[k] = best.ravel()
    return out


class Feats:
    def __init__(self, d, base_npz, log=print):
        self.d = d
        Xall = np.concatenate([d["Xtr"], d["Xte"]])
        self.t = np.concatenate([d["ttr"], d["tte"]])
        self.ntr, N = len(d["ttr"]), len(self.t)
        self.N = N
        self.hh = hours(self.t)
        self.X = Xall
        self.G = gfs_to_wrf(Xall, d).reshape(N, NP, 4).astype(np.float32)
        z = np.load(base_npz)
        assert (z["t"].astype(str) == self.t).all(), "base file rows do not match common.load"
        self.split = str(z["split"])
        self.brows, self.bblk = z["rows"], z["blk"]
        self.bpos = np.full(N, -1, np.int64)
        self.bpos[self.brows] = np.arange(len(self.brows))
        self.D = z["D"].reshape(len(self.brows), NP, 4)                           # float16
        del z
        self.idx = np.concatenate([lag_index(d["ttr"], list(LAGS)), lag_index(d["tte"], list(LAGS)) + self.ntr])
        ts = pd.to_datetime(self.t, format="%Y%m%d%H")
        self.tsd = ((ts - pd.Timestamp("2024-02-18")).total_seconds() / 86400.).values
        # static terrain
        dem = d["dem"].astype(np.float64)
        hdiff, gi, gj = hdiff_of(d)
        dy = np.mean(np.diff(d["wlat"])) * 111200.
        dx = np.mean(np.diff(d["wlon"])) * 111200. * np.cos(np.deg2rad(np.mean(d["wlat"])))
        gy, gx = np.gradient(dem, dy, dx)
        aspect = np.arctan2(-gx, -gy)
        self.static = np.stack([dem, hdiff, np.arctan(np.hypot(gx, gy)), np.sin(aspect), np.cos(aspect),
                                dem - uniform_filter(dem, 3, mode="nearest"), dem - uniform_filter(dem, 7, mode="nearest")],
                               -1).reshape(NP, -1).astype(np.float32)
        PI, PJ = np.meshgrid(gi, gj, indexing="ij")
        self.PI, self.PJ = PI.ravel(), PJ.ravel()
        self.sx8 = winstral(dem, dy, dx).astype(np.float32)
        # derived fields (N, NP) float32
        G = self.G
        Tc = G[..., 1] - 273.15
        e = np.clip(G[..., 0], 1, 100) / 100 * esat(Tc)
        lne = np.log(e / 6.112)
        td = 243.5 * lne / (17.67 - lne) + 273.15
        p = 1013.25 * (1 - 2.25577e-5 * dem.ravel()) ** 5.25588
        q = 1000 * 0.622 * e / (p[None] - 0.378 * e)
        Wm = interp_matrix(d["glat"], d["glon"], d["wlat"], d["wlon"]).astype(np.float32)
        yg = np.asarray(d["glat"], float) * 111200.
        xg = np.asarray(d["glon"], float) * 111200. * np.cos(np.deg2rad(np.mean(d["glat"])))
        Xg = Xall.astype(np.float64)
        eg = np.clip(Xg[..., 0], 1, 100) / 100 * esat(Xg[..., 1] - 273.15)
        dTy, dTx = np.gradient(Xg[..., 1], yg, xg, axis=(1, 2))
        dey, dex = np.gradient(eg, yg, xg, axis=(1, 2))
        dUy, dUx = np.gradient(Xg[..., 2], yg, xg, axis=(1, 2))
        dVy, dVx = np.gradient(Xg[..., 3], yg, xg, axis=(1, 2))
        U, V = Xg[..., 2], Xg[..., 3]
        grid = {"tadv": -(U * dTx + V * dTy) * 3600, "eadv": -(U * dex + V * dey) * 3600,
                "div": (dUx + dVy) * 1e5, "vort": (dVx - dUy) * 1e5}
        interp = {k: (v.reshape(N, -1).astype(np.float32) @ Wm.T) for k, v in grid.items()}
        day = np.array([s[:8] for s in self.t])
        dtr, rhr = np.empty((N, NP), np.float32), np.empty((N, NP), np.float32)
        for dd in np.unique(day):
            r = np.flatnonzero(day == dd)
            dtr[r] = G[r, :, 1].max(0) - G[r, :, 1].min(0)
            rhr[r] = G[r, :, 0].max(0) - G[r, :, 0].min(0)
        u, v = G[..., 2], G[..., 3]
        sector = np.round(np.mod(np.arctan2(-u, -v), 2 * np.pi) / (np.pi / 4)).astype(np.int64) % 8
        sx = self.sx8[sector, np.arange(NP)[None]]
        upslope = u * gx.ravel()[None].astype(np.float32) + v * gy.ravel()[None].astype(np.float32)
        self.der = np.stack([td, q, interp["tadv"], interp["eadv"], interp["div"], interp["vort"], dtr, rhr,
                             125 * (G[..., 1] - td) - hdiff.ravel()[None], sx, upslope, np.hypot(u, v)],
                            -1).astype(np.float32)                                    # (N, NP, 12)
        del Tc, e, lne, td, q, interp, dtr, rhr, sector, sx, upslope, Xg
        self.col = {n: i for i, n in enumerate(NAMES)}
        log(f"Feats: N {N}, base rows {len(self.brows)} ({self.split}), features {len(NAMES)}, "
            f"derived nbytes {self.der.nbytes / 1e6:.0f} MB")

    def zoo5(self, si, pi):
        b = self.bpos[si]
        assert (b >= 0).all(), "row without a zoo5 base"
        return self.G[si, pi] + self.D[b, pi].astype(np.float32)

    def feats(self, si, pi, names=None):
        """(n, len(names)) float32 for (row, pixel) pairs (si index the concatenated train + test rows)."""
        names = NAMES if names is None else names
        full = np.empty((len(si), len(NAMES)), np.float32)
        c = 0
        full[:, c:c + 4] = self.zoo5(si, pi); c += 4
        for j in range(3):
            full[:, c:c + 4] = self.G[self.idx[si, j], pi]; c += 4
        for j in range(3):
            Xl = self.idx[si, j]
            for di in OFF:
                for dj in OFF:
                    full[:, c:c + 4] = self.X[Xl, np.clip(self.PI[pi] + di, 0, 16), np.clip(self.PJ[pi] + dj, 0, 12)]
                    c += 4
        full[:, c:c + 12] = self.der[si, pi]; c += 12
        full[:, c] = self.hh[si] % 6; full[:, c + 1] = self.hh[si]; c += 2
        full[:, c:c + 7] = self.static[pi]; c += 7
        assert c == len(NAMES)
        if names is NAMES:
            return full
        return full[:, [self.col[n] for n in names]]

    def recency(self, si, t_last):
        """max(0.2, exp(-age / 50 d)), age in days vs t_last (the context's last training time, days)."""
        return np.maximum(0.2, np.exp(-(t_last - self.tsd[si]) / 50.)).astype(np.float32)
