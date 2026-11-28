"""El modelo de la competencia aplicado a cualquier GFS (17×13, horas consecutivas): salida WRF 3 km (70×35) RH, T, U, V.

Piezas (las mismas de C15a, ver models/README.md):
  * U-Nets de models/ (fp16, manifest.json): la clase `UNet` se ejecuta desde train/exp/unet.py (no se copia) y la
    preparación de la entrada replica `make_batch` / `predict` de unet.py para las opciones que usan los 20 miembros
    (thermo, hdiff, doury, nolearned, lags). Las estadísticas de normalización y el sesgo por hora y celda salen de
    models/norm_stats.npz, así que no hace falta la data de entrenamiento en tiempo de ejecución.
  * Ridge del producto (config.RIDGE):
      GLtau30 (por defecto), el miembro del zoo8 de C15a (train/exp/t29/zoo.py) con un solo ajuste para todas las
      horas, coeficientes guardados en models/gltau30_full_coef.npz (`build_gltau30`);
      FBn3 (train/exp/fam2/fam_b.py), coeficientes en models/fbn3_full_coef.npz (`build_fbn3`).
  * Modelo de 00 UTC (train/exp/t25/h00.py) desde models/h00_full.npz.
  * Mezcla del producto: 0.60 ens + 0.40 ridge a todas las horas; a las 00 UTC α·h00 + (1 − α)·mezcla; HR en [0, 100].
"""
import json, os, sys, time
import numpy as np

from . import config as K

for _p in (K.ROOT / "train", K.ROOT / "train" / "exp" / "t25"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from common import C, gfs_to_wrf, hours, interp_matrix, lag_index   # noqa: E402  (train/common.py)

UNET_PY = K.ROOT / "train" / "exp" / "unet.py"
MODEL_START, MODEL_END = "# ---------------- model ----------------\n", "\ncfine = "
UNSUPPORTED = ("wind", "daily", "runctx", "clstm", "hourembed", "rotframe", "xbias", "extra_input")
FBN3_LAGS, FBN3_NBR, FBN3_HARM, FBN3_NS = (-2, -1, 0, 1, 2), (-1, 0, 1), 3, 3
FBN3_NF = 4 * len(FBN3_LAGS) + 2 * FBN3_HARM + 4 * FBN3_NS ** 2 * len(FBN3_NBR)    # 134
# GLtau30 = zoo.ZOO["GLtau30"] with zoo.member defaults (a test checks they agree with train/exp/t29/zoo.py)
GL_LAGS, GL_NS, GL_LAM, GL_TAU, GL_HARM = (-2, -1, 0, 1, 2), 3, 0.03, 30., 3
GL_NF = 4 * GL_NS ** 2 * len(GL_LAGS) + 2 * GL_HARM                                  # 186


# ---------------------------------------------------------------- grilla estática
class Grid:
    """Relieve y coordenadas de la competencia (data/static.npz) más los canales estáticos de unet.py."""

    def __init__(self, path=K.STATIC):
        if not os.path.exists(path):
            raise FileNotFoundError(f"no encuentro {path}: baja static.npz de la competencia a data/")
        st = np.load(path)
        self.dem = st["dem"].astype(np.float32)
        self.wlat, self.wlon = st["wrf_lats"], st["wrf_lons"]
        self.glat, self.glon = st["gfs_lats"], st["gfs_lons"]
        self.d = {"glat": self.glat, "glon": self.glon, "wlat": self.wlat, "wlon": self.wlon}
        self.gi = np.abs(self.wlat[:, None] - self.glat[None]).argmin(1)    # fila GFS más cercana por fila WRF
        self.gj = np.abs(self.wlon[:, None] - self.glon[None]).argmin(1)
        self._static = None

    def unet_static(self):
        """(hdiff, static7, GRID coords) exactly as unet.py builds them (static channels before the optional hdiff)."""
        if self._static is not None:
            return self._static
        from scipy.ndimage import gaussian_filter
        d, dem = self.d, self.dem
        _dem = dem.astype(np.float64)
        box = np.full((len(self.glat), len(self.glon)), np.nan)
        for i in np.unique(self.gi):
            for j in np.unique(self.gj):
                m = (self.gi[:, None] == i) & (self.gj[None, :] == j)
                if m.any():
                    box[i, j] = _dem[m].mean()
        _ok = np.argwhere(~np.isnan(box))
        for i, j in np.argwhere(np.isnan(box)):
            k = _ok[np.abs(_ok - [i, j]).sum(1).argmin()]; box[i, j] = box[k[0], k[1]]
        dem_gfs = (interp_matrix(d["glat"], d["glon"], d["wlat"], d["wlon"]) @ box.ravel()).reshape(_dem.shape)
        hdiff = (_dem - dem_gfs).astype(np.float32)
        dz = (dem - dem.mean()) / dem.std()
        gy, gx = np.gradient(dem / 3000.0)
        lap = gaussian_filter(dem, 1) - gaussian_filter(dem, 4)
        anom = dem - gaussian_filter(dem, 4.5)
        LAT, LON = np.meshgrid(self.wlat, self.wlon, indexing="ij")
        static = [dz, gx * 10, gy * 10, lap / lap.std(), anom / anom.std(),
                  (LAT - LAT.mean()) / LAT.std(), (LON - LON.mean()) / LON.std()]
        sy = (LAT - self.glat[0]) / (self.glat[-1] - self.glat[0]) * 2 - 1
        sx = (LON - self.glon[0]) / (self.glon[-1] - self.glon[0]) * 2 - 1
        self._static = (hdiff, static, np.stack([sx, sy], -1)[None])
        return self._static

    def nearest(self, lat, lon):
        return int(np.abs(self.wlat - lat).argmin()), int(np.abs(self.wlon - lon).argmin())


# ---------------------------------------------------------------- U-Nets
def thermo_base(G, hdiff):
    """unet.py --thermo: dewpoint-based RH / T adjusted to the DEM height (same expressions, in place on a copy)."""
    G = G.copy()
    Tc = G[..., 1] - 273.15
    es = lambda t: 6.112 * np.exp(17.62 * t / (243.12 + t))
    e = np.clip(G[..., 0], 1, 100) / 100 * es(Tc)
    Td = 243.12 * np.log(e / 6.112) / (17.62 - np.log(e / 6.112))
    T2 = Tc - 0.0065 * hdiff
    Td2 = np.minimum(Td - 0.002 * hdiff, T2)
    G[..., 0] = np.clip(100 * es(Td2) / es(T2), 0, 100)
    G[..., 1] = T2 + 273.15
    return G


def _model_namespace(grid_coords, L, torch):
    """Execute the model section of train/exp/unet.py (Block, ConvLSTM, UNet) with its globals GRID and L."""
    import torch.nn as nn, torch.nn.functional as F
    src = UNET_PY.read_text()
    assert src.count(MODEL_START) == 1 and MODEL_END in src, "train/exp/unet.py model section markers changed"
    body = src[src.index(MODEL_START):src.index(MODEL_END, src.index(MODEL_START))]
    g = {"__name__": "unet_model", "np": np, "torch": torch, "nn": nn, "F": F, "L": L,
         "GRID": torch.tensor(grid_coords, dtype=torch.float32)}
    exec(compile(body, str(UNET_PY), "exec"), g)
    return g


def load_manifest():
    return json.load(open(K.MANIFEST))


def select_members(spec=None):
    """Members from manifest.json: None / 'all' = the 20; an int n = the first n; or a comma list of names."""
    mem = load_manifest()["members"]
    if spec in (None, "", "all", "todos"):
        return mem
    if str(spec).isdigit():
        n = int(spec)
        assert 1 <= n <= len(mem), f"--miembros must be 1..{len(mem)}"
        return mem[:n]
    names = [s.strip() for s in str(spec).split(",") if s.strip()]
    by = {m["name"]: m for m in mem}
    missing = [n for n in names if n not in by]
    assert not missing, f"unknown members {missing}"
    return [by[n] for n in names]


def predict_unets(X, times, grid, members, threads=2, batch=16, log=print):
    """Each member's prediction on X (H,17,13,4), times 'YYYYMMDDHH' consecutive hours. Returns the equal mean
    (H,70,35,4) float32 (RH not clipped, as ens20 in C15a) and the seconds per member."""
    import torch
    torch.set_num_threads(max(1, int(threads)))
    hdiff, static7, coords = grid.unet_static()
    ns = np.load(K.NORM_STATS)
    G_plain = gfs_to_wrf(X, grid.d).astype(np.float32)
    hall = hours(times)
    Ct = torch.tensor(C, dtype=torch.float32)[None, :, None, None]
    ang = 2 * np.pi * torch.tensor(hall).float() / 24
    hh_all = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None]
    acc, secs = None, {}
    for m in members:
        t0 = time.time()
        a = m["args"]
        bad = [k for k in UNSUPPORTED if a.get(k)]
        assert not bad and a.get("target", "bias") == "bias", f"{m['name']}: options not supported here {bad}"
        lags = [int(x) for x in a["lags"].split(",")]
        L = len(lags)
        var = m["variant"]
        corr = ns[f"{var}/corr"]; mu_g, sd_g = ns[f"{var}/mu_g"], ns[f"{var}/sd_g"]
        mu_x, sd_x = ns[f"{var}/mu_x"], ns[f"{var}/sd_x"]
        G = thermo_base(G_plain, hdiff) if a.get("thermo") else G_plain
        base = (G + corr[hall]).astype(np.float32)
        Gn = torch.tensor(np.ascontiguousarray((G - mu_g) / sd_g), dtype=torch.float32).permute(0, 3, 1, 2)
        Xn = torch.tensor(np.ascontiguousarray((X - mu_x) / sd_x), dtype=torch.float32).permute(0, 3, 1, 2)
        corr_t = torch.tensor(np.ascontiguousarray(corr / C.astype(np.float32)), dtype=torch.float32).permute(0, 3, 1, 2)
        st = static7 + ([hdiff / hdiff.std()] if a.get("hdiff") else [])
        S_t = torch.tensor(np.stack(st).astype(np.float32))[None]
        idx_t = torch.tensor(lag_index(times, lags))
        h_t = torch.tensor(hall)
        g = _model_namespace(coords, L, torch)
        cfine = 4 * L * (3 if a.get("doury") else 1) + 4 + S_t.shape[1] + 2
        net = g["UNet"](cfine, 4 * L + 2, a["width"], a["drop"])
        sd = torch.load(K.MODELS / m["file"], map_location="cpu")
        net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})
        net.eval()
        out = []
        with torch.no_grad():
            for k in range(0, len(times), batch):
                b = torch.arange(k, min(k + batch, len(times)))
                B = len(b)
                lag_i = idx_t[b]
                gg = Gn[lag_i].reshape(B, 4 * L, 70, 35)
                if a.get("doury"):
                    gm, gs = gg.mean((2, 3), keepdim=True), gg.std((2, 3), keepdim=True) + 1e-3
                    gg = torch.cat([(gg - gm) / gs, gm.expand(-1, -1, 70, 35), gs.expand(-1, -1, 70, 35)], 1)
                x = Xn[lag_i].reshape(B, 4 * L, 17, 13)
                hh = hh_all[b]
                fine = torch.cat([gg, corr_t[h_t[b]], S_t.expand(B, -1, -1, -1), hh.expand(B, 2, 70, 35)], 1)
                coarse = torch.cat([x, hh.expand(B, 2, 17, 13)], 1)
                r = net(fine, coarse, hr=h_t[b]) * Ct
                out.append((torch.tensor(base[b.numpy()]).permute(0, 3, 1, 2) + r).permute(0, 2, 3, 1).numpy())
        P = np.concatenate(out)
        P[..., 0] = np.clip(P[..., 0], 0, 100)                 # unet.py predict clips each member
        acc = P if acc is None else acc + P
        secs[m["name"]] = round(time.time() - t0, 2)
        log(f"  U-Net {m['name']}: {secs[m['name']]} s")
        del net, sd, g, Gn, Xn, base
    return (acc / len(members)).astype(np.float32), secs


# ---------------------------------------------------------------- FBn3 (fam_b.py) con coeficientes guardados
def fbn3_context(times, grid):
    """Lag indices (per period, common.lag_index), hour harmonics and nearest GFS cell per pixel, as in fam_b.py."""
    ang = 2 * np.pi * hours(times) / 24
    harm = np.stack([f(k * ang) for k in range(1, FBN3_HARM + 1) for f in (np.sin, np.cos)], 1).astype(np.float32)
    PI, PJ = np.meshgrid(grid.gi, grid.gj, indexing="ij")
    return {"idx": lag_index(times, list(FBN3_LAGS)), "idxn": lag_index(times, list(FBN3_NBR)), "harm": harm,
            "PI": PI.ravel(), "PJ": PJ.ravel()}


def fbn3_features(G, X, ctx, pix, rows):
    """fam_b.py `features` for pixels `pix` and rows `rows` of an arbitrary period: (len(rows), len(pix), 134) float64.
    G = gfs_to_wrf(X) reshaped (N, 2450, 4); ctx = fbn3_context(times, grid)."""
    idx, idxn, harm, PI, PJ = ctx["idx"], ctx["idxn"], ctx["harm"], ctx["PI"], ctx["PJ"]
    off = range(-(FBN3_NS // 2), FBN3_NS // 2 + 1)
    parts = [G[np.ix_(idx[rows, j], pix)] for j in range(len(FBN3_LAGS))]
    for j in range(len(FBN3_NBR)):
        Xl = X[idxn[rows, j]]
        for di in off:
            for dj in off:
                parts.append(Xl[:, np.clip(PI[pix] + di, 0, 16), np.clip(PJ[pix] + dj, 0, 12)])
    parts.append(np.broadcast_to(harm[rows][:, None], (len(rows), len(pix), harm.shape[1])))
    return np.concatenate(parts, -1).astype(np.float64)


def build_fbn3(out_path=K.FBN3_COEF, chunk=35, log=print):
    """Refit FBn3_full exactly as fam_b.py --split full (all training hours, λ/n per variable from the manifest,
    eigh solve) on the OFFICIAL training data only, and store the folded coefficients compactly:
      residual(p) = f(p) · W[p] + b[p],  P = GFS_interp(lag 0) + residual,  W (2450,134,4) and b (2450,4) float32."""
    from common import load
    d = load()
    grid = Grid()
    X, t, ntr = d["Xtr"], d["ttr"], len(d["ttr"])
    NP = 70 * 35
    G = gfs_to_wrf(X, grid.d).reshape(ntr, NP, 4)
    Y = d["Ytr"].reshape(ntr, NP, 4)
    lam = np.array([K.FBN3_LAMBDA[v] for v in ("RH", "T", "U", "V")])
    rows = np.arange(ntr)
    ctx = fbn3_context(t, grid)
    W = np.zeros((NP, FBN3_NF, 4), np.float64); b = np.zeros((NP, 4), np.float64)
    t0 = time.time()
    for s in range(0, NP, chunk):
        pix = np.arange(s, min(s + chunk, NP))
        A = fbn3_features(G, X, ctx, pix, rows)
        mu, sd = A.mean(0), A.std(0) + 1e-6
        A = ((A - mu) / sd).transpose(1, 0, 2)
        R = (Y[:, pix] - G[:, pix]).astype(np.float64)
        rm = R.mean(0)
        R = (R - rm).transpose(1, 0, 2)
        e, Q = np.linalg.eigh(A.transpose(0, 2, 1) @ A)
        QB = Q.transpose(0, 2, 1) @ (A.transpose(0, 2, 1) @ R)                         # (c,F,4)
        coef = np.stack([Q @ (QB[..., v] / (np.maximum(e, 0) + lam[v] * ntr))[..., None] for v in range(4)], -1)[:, :, 0]
        W[pix] = coef / sd[..., None]
        b[pix] = rm - np.einsum("cf,cfv->cv", mu / sd, coef)
        if s % (chunk * 14) == 0:
            log(f"  FBn3 píxeles {s}/{NP} ({time.time() - t0:.0f} s)")
    np.savez_compressed(out_path, W=W.astype(np.float32), b=b.astype(np.float32), lambda_over_n=lam,
                        lags=np.array(FBN3_LAGS), nbr=np.array(FBN3_NBR), harm=FBN3_HARM, nsize=FBN3_NS,
                        n_fit=ntr, fit_times=np.array([t[0], t[-1]]))
    log(f"FBn3 guardado en {out_path} ({os.path.getsize(out_path) / 1e6:.1f} MB, {time.time() - t0:.0f} s)")
    return out_path


def predict_fbn3(X, times, grid, coef_path=K.FBN3_COEF, chunk=245):
    """FBn3 prediction (H,70,35,4) float32 from the stored coefficients; RH clipped (as zoo.load_fbn3)."""
    if not os.path.exists(coef_path):
        raise FileNotFoundError(f"{coef_path} no existe: corre `python -m app.engine construir-fbn3`")
    z = np.load(coef_path)
    W, b = z["W"].astype(np.float64), z["b"].astype(np.float64)
    n, NP = len(times), 70 * 35
    G = gfs_to_wrf(X, grid.d).reshape(n, NP, 4)
    rows = np.arange(n)
    ctx = fbn3_context(times, grid)
    P = np.empty((n, NP, 4), np.float32)
    for s in range(0, NP, chunk):
        pix = np.arange(s, min(s + chunk, NP))
        A = fbn3_features(G, X, ctx, pix, rows)
        P[:, pix] = (np.einsum("ncf,cfv->ncv", A, W[pix]) + b[pix][None] + G[:, pix]).astype(np.float32)
    P = P.reshape(n, 70, 35, 4)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


# ---------------------------------------------------------------- GLtau30 (zoo.py) con coeficientes guardados
def gl_groups(grid):
    """Pixel -> group id (nearest GFS cell, gi * 13 + gj, as zoo.Context), the sorted group ids and their cells."""
    PI, PJ = [a.ravel() for a in np.meshgrid(grid.gi, grid.gj, indexing="ij")]
    gid = PI * 13 + PJ
    groups = np.unique(gid)
    return gid, groups, groups // 13, groups % 13


def gl_harm(hh):
    """3 hour harmonics, float64, same order as zoo.Context.harm (sin, cos of k·angle, k = 1..3)."""
    ang = 2 * np.pi * np.asarray(hh) / 24
    return np.stack([f(k * ang) for k in range(1, GL_HARM + 1) for f in (np.sin, np.cos)], 1)


def gl_design(XL, i0, j0, harm):
    """zoo.member design matrix of one group: the 4 GFS variables on the ns×ns cells around (i0, j0) (edge-clipped)
    at every lag (XL[l] = X at t + lag l), then the hour harmonics. (n, 186) float64."""
    off = range(-(GL_NS // 2), GL_NS // 2 + 1)
    A = np.concatenate([XL[l][:, np.clip(i0 + di, 0, 16), np.clip(j0 + dj, 0, 12)]
                        for l in range(len(GL_LAGS)) for di in off for dj in off], 1).astype(np.float64)
    return np.c_[A, harm]


def fit_gltau30(ctx, tri, log=print):
    """GLtau30 fitted on training rows `tri` of a zoo.Context exactly as zoo.member(sig=None, lam=0.03, tau=30)
    (recency weights exp(-age/30 d), rows < 1e-4 of the max weight dropped, weighted standardisation, weighted
    intercept, penalty lam·Σw·I, float64 solve), returning the coefficients instead of a prediction:
      residual(pixel p of group g) = ((f − mu[g]) / sd[g]) · W[p] + b[p]   (f = gl_design row; P = GFS_interp + residual)
    """
    assert tri.max() < ctx.ntr, "fit rows must be training rows"
    li = ctx.lag_rows(GL_LAGS)
    rec = np.exp(-(ctx.tsd[tri].max() - ctx.tsd[tri]) / GL_TAU)
    sel = rec > 1e-4 * rec.max()
    rows, ww = tri[sel], rec[sel]
    sw = ww.sum()
    XL = [ctx.X[li[rows, l]] for l in range(len(GL_LAGS))]
    harm = ctx.harm[rows]
    ng, NP = len(ctx.groups), len(ctx.gid)
    W = np.zeros((NP, GL_NF, 4), np.float32)
    b = np.zeros((NP, 4), np.float64)
    mu_g, sd_g = np.zeros((ng, GL_NF)), np.zeros((ng, GL_NF))
    cell = np.zeros((ng, 2), np.int64)
    t0 = time.time()
    for k, g in enumerate(ctx.groups):
        pix = np.flatnonzero(ctx.gid == g)
        i0, j0 = ctx.PI[pix[0]], ctx.PJ[pix[0]]
        At = gl_design(XL, i0, j0, harm)
        Rt = (ctx.Yf[np.ix_(rows, pix)] - ctx.G[np.ix_(rows, pix)]).reshape(len(rows), -1).astype(np.float64)
        mu = (ww[:, None] * At).sum(0) / sw
        sd = np.sqrt((ww[:, None] * (At - mu) ** 2).sum(0) / sw) + 1e-6
        Z = (At - mu) / sd
        rm = (ww[:, None] * Rt).sum(0) / sw
        Zw = Z * ww[:, None]
        coef = np.linalg.solve(Zw.T @ Z + GL_LAM * sw * np.eye(Z.shape[1]), Zw.T @ (Rt - rm))
        W[pix] = coef.reshape(GL_NF, len(pix), 4).transpose(1, 0, 2)
        b[pix] = rm.reshape(len(pix), 4)
        mu_g[k], sd_g[k], cell[k] = mu, sd, (i0, j0)
    log(f"  GLtau30: {ng} grupos, {len(rows)} horas de ajuste ({time.time() - t0:.0f} s)")
    t_fit = ctx.t[tri]
    return {"W": W, "b": b, "mu": mu_g, "sd": sd_g, "groups": ctx.groups.astype(np.int64), "cell": cell,
            "gid": ctx.gid.astype(np.int64), "lags": np.array(GL_LAGS), "nsize": GL_NS, "harm": GL_HARM,
            "lam": GL_LAM, "tau_days": GL_TAU, "n_fit": len(rows), "fit_times": np.array([t_fit[0], t_fit[-1]])}


def save_gltau30(coef, out_path):
    np.savez_compressed(out_path, **coef)
    return out_path


def build_gltau30(out_path=K.GLTAU30_COEF, log=print):
    """Refit GLtau30 on ALL official training hours (zoo.py --fold full) and store its coefficients (~7 MB).
    Deterministic: no randomness, float64 solve; ~20 s and ~1 GB."""
    sys.path.insert(0, str(K.ROOT / "train" / "exp" / "t29"))
    import zoo
    assert zoo.ZOO["GLtau30"] == {"lam": GL_LAM, "tau": GL_TAU}, zoo.ZOO["GLtau30"]
    t0 = time.time()
    ctx = zoo.Context()
    tri, _ = ctx.rows("full")
    save_gltau30(fit_gltau30(ctx, tri, log=log), out_path)
    log(f"GLtau30 guardado en {out_path} ({os.path.getsize(out_path) / 1e6:.1f} MB, {time.time() - t0:.0f} s)")
    return out_path


def predict_gltau30(X, times, grid, coef=K.GLTAU30_COEF, rows=None):
    """GLtau30 prediction (len(rows), 70, 35, 4) float32 at EVERY hour from stored coefficients (path or dict);
    lags from common.lag_index over the whole period `times`; RH clipped (as zoo.member). rows: subset of times."""
    if not isinstance(coef, dict):
        if not os.path.exists(coef):
            raise FileNotFoundError(f"{coef} no existe: corre `python -m app.engine construir-gltau30`")
        z = np.load(coef)
        coef = {k: z[k] for k in z.files}
    gid, groups, _, _ = gl_groups(grid)
    assert (coef["gid"] == gid).all() and (coef["groups"] == groups).all(), "grilla distinta a la del ajuste"
    assert tuple(coef["lags"]) == GL_LAGS and int(coef["nsize"]) == GL_NS and int(coef["harm"]) == GL_HARM
    rows = np.arange(len(times)) if rows is None else np.asarray(rows)
    li = lag_index(times, list(GL_LAGS))
    XL = [X[li[rows, l]] for l in range(len(GL_LAGS))]
    harm = gl_harm(hours(np.asarray(times)[rows]))
    n = len(rows)
    P = gfs_to_wrf(X[rows], grid.d).reshape(n, -1, 4)                              # float32, as zoo.member's P
    for k, g in enumerate(groups):
        pix = np.flatnonzero(gid == g)
        i0, j0 = coef["cell"][k]
        Z = (gl_design(XL, i0, j0, harm) - coef["mu"][k]) / coef["sd"][k]
        cf = coef["W"][pix].astype(np.float64).transpose(1, 0, 2).reshape(GL_NF, -1)
        P[:, pix] += (Z @ cf + coef["b"][pix].reshape(-1)).reshape(n, len(pix), 4)
    P = P.reshape(n, 70, 35, 4)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def predict_ridge(name, X, times, grid):
    """The product ridge member by name (config.RIDGES)."""
    if name == "GLtau30":
        return predict_gltau30(X, times, grid)
    if name == "FBn3":
        return predict_fbn3(X, times, grid)
    raise ValueError(f"ridge desconocida {name!r}: usa una de {K.RIDGES}")


# ---------------------------------------------------------------- modelo de 00 UTC (h00.py)
def predict_h00(X, times, grid, path=K.H00_FILE):
    """00 UTC cold-start model on the 00 UTC frames of X: (n00, 70, 35, 4) and the boolean mask of those frames."""
    import h00 as H
    m = H.load_h00(str(path))
    j0 = hours(times) == 0
    if not j0.any():
        return np.zeros((0, 70, 35, 4), np.float32), j0
    return H.predict_h00(m, X[j0], gfs_to_wrf(X, grid.d)[j0]), j0


# ---------------------------------------------------------------- mezcla del producto
def combine(ens, ridge, H0, m00, w_unet=K.PESO_UNET, w_ridge=K.PESO_RIDGE, alpha=K.ALPHA00):
    """Product blend at every hour: B = w_unet·ens + w_ridge·ridge (RH clipped); on the 00 UTC frames
    α·h00 + (1 − α)·B; then RH clipped. At the scored hours this is bh_repro.assemble with members [ens, ridge]."""
    B = (ens * np.float32(w_unet) + ridge * np.float32(w_ridge)).astype(np.float32)
    B[..., 0] = np.clip(B[..., 0], 0, 100)
    if m00.any():
        al = np.asarray(alpha, np.float64).astype(np.float32)
        B[m00] = al * H0 + (1 - al) * B[m00]
    B[..., 0] = np.clip(B[..., 0], 0, 100)
    return B


def run_model(X, times, grid=None, members=None, threads=2, ridge=None, log=print):
    """GFS (H,17,13,4) + times → product fields (H,70,35,4) RH %, T K, U, V m/s (row 0 = south) and timing info.
    ridge: config.RIDGES name (default config.RIDGE = GLtau30)."""
    grid = grid or Grid()
    ridge = ridge or K.RIDGE
    if ridge not in K.RIDGES:
        raise ValueError(f"ridge desconocida {ridge!r}: usa una de {K.RIDGES}")
    members = select_members(members) if not isinstance(members, list) else members
    t0 = time.time()
    ens, secs = predict_unets(X, times, grid, members, threads=threads, log=log)
    t1 = time.time()
    rg = predict_ridge(ridge, X, times, grid)
    t2 = time.time()
    H0, m00 = predict_h00(X, times, grid)
    P = combine(ens, rg, H0, m00)
    info = {"miembros_unet": [m["name"] for m in members], "ridge": ridge,
            "segundos": {"unets": round(t1 - t0, 1), ridge.lower(): round(t2 - t1, 1),
                         "h00_mezcla": round(time.time() - t2, 1)}, "segundos_por_miembro": secs}
    return P, info
